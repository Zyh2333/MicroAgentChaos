"""Human-readable sample identities for hashed artifacts; never sent to the LLM."""
from collections import defaultdict
import json
from pathlib import Path
from ..io import sample_key, write_json
from . import resume


def sample_metadata(case):
    key = sample_key(case)
    return {"sample_id": key, "sample_name": case.name, "sample_path": str(case.path),
            "sample_path_absolute": str(case.path.resolve()),
            "topology_mode": case.topology_mode, "fault_mode": case.fault_mode, "load": case.load,
            "fault_type": case.label.get("fault_type"),
            **({"namespace": case.namespace, "application": case.application} if case.namespace else {}),
            "artifact": f"{key}.json", "conversation_jsonl": f"{key}.conversation.jsonl",
            "conversation_log": f"{key}.conversation.log"}


def cases_from_mapping(payload, cases, *, dataset, data_root):
    """Resolve a saved selection in order, including after moving the data root."""
    batches = payload.get("batches") or []
    if not batches or any(batch.get("dataset") != dataset for batch in batches):
        raise ValueError("样本映射的数据集与 --dataset 不一致")

    by_semantic = defaultdict(list)
    by_relative = {}
    for case in cases:
        semantic, relative = resume.case_keys(case, data_root, dataset)
        by_semantic[semantic].append(case)
        if relative is not None:
            by_relative[relative] = case

    selected, paths = [], set()
    for entry in payload["samples"].values():
        semantic = resume._semantic(entry, dataset)
        relative = resume._relative(entry, resume._batch_for(entry, batches))
        if relative is not None:
            case = by_relative.get((*semantic[:4], relative))
        else:
            matches = by_semantic.get(semantic, [])
            if len(matches) > 1:
                raise ValueError(f"样本映射匹配到多个样本：{entry['sample_path']}")
            case = next(iter(matches), None)
        if case is None:
            raise ValueError(f"当前数据根目录和筛选条件下找不到已选样本：{entry['sample_path']}")
        if case.path in paths:
            raise ValueError(f"样本映射包含重复样本：{case.path}")
        paths.add(case.path)
        selected.append(case)
    return selected


def write_mapping(folder, cases, *, dataset, tag, data_root, identities=None, variant=None,
                  sample_selection=None):
    """Write the full planned sample list before diagnosing the first sample."""
    path = Path(folder) / "mapping.json"
    payload = (json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
        "schema_version": 1, "hash_scheme": "sha256(str(case.path).encode('utf-8'))[:16]",
        "artifact_paths_relative_to": "mapping.json parent directory", "batches": [], "samples": {}})
    if variant is not None:
        payload["agent_variant"] = variant
    if sample_selection is not None:
        payload["sample_selection"] = sample_selection
    batch = {"dataset": dataset, "tag": tag, "batch_id": path.parent.name,
             "data_root": str(data_root), "data_root_absolute": str(Path(data_root).resolve())}
    if batch not in payload["batches"]:
        payload["batches"].append(batch)
    for entry in identities if identities is not None else map(sample_metadata, cases):
        key = entry["sample_id"]
        existing = payload["samples"].get(key)
        if existing and existing["sample_path"] != entry["sample_path"] and identities is None:
            raise ValueError("样本短哈希冲突，不能覆盖已有 mapping")
        payload["samples"][key] = entry
    write_json(path, payload)
    return path
