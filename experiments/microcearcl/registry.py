"""Data queries and layer hypothesis reviews, without semantic log templates."""
import importlib
import json
from .core import number
from .rules import LAYERS, TYPES, SERVICE_RULES, rule_lookup
from .utils.observation_summary import READERS, SERVICE_READERS, read
from .utils.native_data import services

CHECKS = ('check_layer',)
SUBMITS = ('submit_layer',)
DIAGNOSES = ('submit_diagnosis',)
SUBMISSION_TOOLS = SUBMITS + DIAGNOSES
EXTRA = ('read_evidence', 'read_evidence_graph')
LAYER_TO_TOOL = {layer: 'check_layer' for layer in LAYERS}
BASIC = CHECKS + EXTRA + SUBMISSION_TOOLS
MODULES = READERS + BASIC
# check_layer remains available internally (tests, dry runs) but the LLM-facing
# entry points are submit_layer (Stage 1) and submit_diagnosis (Stage 2).
PUBLIC = tuple(name for name in MODULES if name not in CHECKS)
STAGE_TOOLS = {1: SUBMITS, 2: DIAGNOSES}


def referenced_records(value):
    if isinstance(value, dict):
        if value.get('ref') or value.get('references'):
            yield value
        else:
            for child in value.values():
                yield from referenced_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from referenced_records(child)


class Registry:
    def __init__(self, sample):
        self.sample = sample
        self.service_level = sample.metric_trace_only
        self.layers = tuple(services(sample)) if self.service_level else LAYERS
        self.types = {} if self.service_level else TYPES
        self.rules = rule_lookup(dict.fromkeys(self.layers, SERVICE_RULES) if self.service_level else None)
        self.order_field = 'service_order' if self.service_level else 'layer_order'
        self.readers = SERVICE_READERS if self.service_level else READERS
        self.modules = {name: importlib.import_module(f'{__package__}.tools.{name}')
                        for name in (*self.readers, *BASIC)}
        self.evidence, self.mechanisms, self.calls = {}, {}, []
        self.exposed_mechanisms = set()
        self.verifications = []
        self.dedupe = {}
        self.agent = None  # set by CounterfactualAgent; submit_layer needs the ledger

    def schemas(self, keep=None, stage=1):
        allowed = STAGE_TOOLS.get(stage, ())
        names = [name for name in self.modules if name not in CHECKS
                 and (name not in SUBMISSION_TOOLS or name in allowed)]
        if keep is not None:
            names = [name for name in names if name in keep]
        # The graph tool only exists when the bridge is enabled for this run.
        if getattr(self.agent, 'evidence_graph', None) is None:
            names = [name for name in names if name != 'read_evidence_graph']
        return [{'type': 'function', 'function': {'name': name, 'description': self._description(name),
            'parameters': {'type': 'object', 'properties': self._properties(name), 'additionalProperties': False}}}
                for name in names]

    def invoke(self, name, arguments=None, stage=1):
        if name not in self.modules:
            raise ValueError('未知数据工具；不提供日志规则分类工具')
        arguments = {} if arguments is None else arguments
        properties = self._properties(name)
        if not isinstance(arguments, dict):
            raise ValueError('工具参数必须为 JSON object')
        if name in DIAGNOSES and getattr(self.agent, 'budget_fallback_candidates', None) is not None:
            return self.modules[name].run(self.agent, arguments, stage)
        unknown = sorted(set(arguments) - set(properties))
        if unknown:
            # Name the offending keys: a bare "unsupported argument" leaves the
            # model resending the same invented field.
            raise ValueError(f'不支持的工具参数：{", ".join(unknown)}；'
                             f'可用参数：{", ".join(sorted(properties)) or "（无）"}')
        for key, value in arguments.items():
            schema = properties[key]
            kind = schema['type']
            if (kind == 'string' and not isinstance(value, str) or kind == 'integer' and type(value) is not int
                    or kind == 'number' and not number(value) or kind == 'array' and not isinstance(value, list)):
                raise ValueError(f'{key} 参数类型错误')
            if 'minimum' in schema and value < schema['minimum'] or 'maximum' in schema and value > schema['maximum']:
                raise ValueError(f'{key} 超出允许范围')
            if 'enum' in schema and value not in schema['enum']:
                raise ValueError(f'{key} 不在允许选项中')
        if name in SUBMISSION_TOOLS:
            if self.agent is None:
                raise ValueError(f'{name} 需要 agent 上下文')
            return self.modules[name].run(self.agent, arguments, stage)
        if name in CHECKS:
            self.calls.append(name)
            from .utils.summarize import clean
            return clean(self.modules[name].review(self, arguments, stage))
        if name in EXTRA:
            self.calls.append(name)
            return self.modules[name].run(self, arguments)
        service = arguments.get('service')
        if service is not None and service not in services(self.sample):
            raise ValueError('service 必须来自已读取的数据清单')
        limit = arguments.get('limit', 12)
        key = (stage, name, json.dumps(arguments, ensure_ascii=False, sort_keys=True))
        if key in self.dedupe:
            prior = self.dedupe[key]
            return {'evidence_id': prior, 'duplicate_of': prior,
                    'note': '相同查询本阶段已执行；直接引用该 evidence_id 下的记录，'
                            '或用 read_evidence 展开'}
        self.calls.append(name)
        result = read(self.sample, name, service, limit,
                      **{k: v for k, v in arguments.items() if k not in ('service', 'limit')})
        eid = f'observation-{len(self.calls)}'
        self.evidence[eid] = {'value': None, 'tool': name, 'reason': '数据查询；语义由 LLM 推理'}
        for i, record in enumerate(referenced_records(result), 1):
            refs = [record['ref']] if record.get('ref') else record['references']
            text = record.get('text')
            if text is None:
                text = json.dumps(record.get('data', record), ensure_ascii=False)
            if not text.strip():
                continue
            rid = f'{eid}:record:{i}'
            record['evidence_id'] = rid
            self.evidence[rid] = {'kind': 'raw_observation', 'value': None, 'tool': name,
                'stage': stage, 'text': text, 'references': refs,
                'reason': '程序仅核验引用来源，诊断语义由 LLM 判断'}
        self.dedupe[key] = eid
        return {'evidence_id': eid, 'data': result}

    def _properties(self, name):
        if name in DIAGNOSES and getattr(self.agent, 'budget_fallback_candidates', None) is not None:
            order = {'type': 'array', 'items': {'type': 'string'}}
            if self.service_level:
                return {'service_order': order}
            return {'layer_order': order, 'diagnoses': {'type': 'array', 'items': {
                'type': 'object', 'properties': {'layer': {'type': 'string'}, 'fault_type': {'type': 'string'}},
                'required': ['layer', 'fault_type']}}}
        properties = {'limit': {'type': 'integer', 'minimum': 1, 'maximum': 100}} if name in self.readers else {}
        properties.update(getattr(self.modules[name], 'PARAMETERS', {}))
        graph = getattr(self.agent, 'verify_candidate_worklist', False)
        if name in SUBMITS and not graph:
            properties.pop('unknown_rules', None)
        if self.service_level and name in SUBMITS:
            properties['layer'] = {'type': 'string', 'enum': list(self.layers),
                                   'description': '来自清单的候选服务名'}
        if self.service_level and name in DIAGNOSES:
            properties['service_order'] = properties.pop('layer_order')
            properties.pop('diagnoses')
        return properties

    def _description(self, name):
        if name in DIAGNOSES and getattr(self.agent, 'budget_fallback_candidates', None) is not None:
            return '轮次耗尽后的最终提交，只填写服务排序。' if self.service_level else (
                '轮次耗尽后的最终提交，只填写候选层排序 layer_order 和类型排序 diagnoses。'
                '每条 diagnoses 只填写 layer 和 fault_type。')
        if self.service_level and name in SUBMITS:
            return '提交一个候选服务的增量判断，layer 填服务名，附该服务的 R、CF 和 C 证据。'
        if self.service_level and name in DIAGNOSES:
            if getattr(self.agent, 'verify_candidate_worklist', False):
                return '一次提交全部 Stage 1 候选服务的 service_order，可引用图中的排序对照。'
            return '提交 Stage 2 服务排名 service_order、排序依据 ranking_basis 及 explanation。'
        if name in DIAGNOSES and getattr(self.agent, 'verify_candidate_worklist', False):
            return '一次提交全部 Stage 1 候选层的 layer_order 和所有类型的 diagnoses，各类型须引用已入图的原始记录并说明依据。'
        return self.modules[name].DESCRIPTION
