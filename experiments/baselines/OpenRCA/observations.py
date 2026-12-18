"""Expose the benchmark's scoped observation tools to OpenRCA's Executor."""
import json

from experiments.microcearcl.registry import Registry
from experiments.microcearcl.utils.observation_evidence import raw_fact
from experiments.microcearcl.utils.transcript_budget import bounded


class FaultDomainTools:
    def __init__(self, sample, context_budget):
        self.registry = Registry(sample)
        self.names = (*self.registry.readers, "read_evidence")
        self.schemas = self.registry.schemas(keep=self.names)
        self.context_budget = context_budget
        self.boundary_groups = {}

    def invoke(self, name, arguments):
        try:
            if name not in self.names:
                raise ValueError("Unknown observation tool")
            output = self.registry.invoke(name, arguments)
            if name == "compare_presence" and "duplicate_of" not in output:
                rows = output["data"]["services"].values()
                covered = [row for row in rows if row.get("evidence_id") and row.get("scanned_files")]
                if len(covered) > 1 and any(row.get("count") for row in covered):
                    self.boundary_groups[output["evidence_id"]] = {row["evidence_id"] for row in covered}
            output = bounded(output, self.context_budget)
        except (ValueError, TypeError, KeyError) as exc:
            output = {"error": str(exc)}
        return json.dumps(output, ensure_ascii=False, allow_nan=False)

    def evidence(self):
        for eid in self.registry.evidence:
            if fact := raw_fact(self.registry, eid):
                tool = fact["tool"]
                boundary = eid in self.boundary_groups.get(eid.split(":record:", 1)[0], ())
                yield {"id": eid, "channel": "boundary" if boundary else tool,
                       "tool": tool, "references": fact["references"], "observed": fact["text"]}
