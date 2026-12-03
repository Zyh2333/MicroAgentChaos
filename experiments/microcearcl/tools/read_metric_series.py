"""Page through timestamped observations from the selected metric namespace."""
import csv

from ..core import number, reference
from ..service_io import METRIC_FILES
from ..utils.native_data import epoch

NAME = "read_metric_series"
DESCRIPTION = ("读取指定 CSV 的时序观测。metric 指列名的 & 后缀，例如 cpu_usage、mem_usage 或 p99。"
               "使用 service、起止时间（epoch 秒）和 offset 缩小查询。缺测返回 null。")
PARAMETERS = {
    "file": {"type": "string", "enum": list(METRIC_FILES)},
    "service": {"type": "string"}, "metric": {"type": "string"},
    "start": {"type": "number"}, "end": {"type": "number"},
    "offset": {"type": "integer", "minimum": 0},
}


def metric_value(raw):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if number(value) and value >= 0 else None


def query(sample, file="svc_metric.csv", service=None, metric=None, start=None, end=None, offset=0, limit=12):
    if file not in METRIC_FILES:
        raise ValueError("file 必须是已列出的指标 CSV")
    if start is not None and end is not None and start >= end:
        raise ValueError("start 必须小于 end")
    if file in ("svc_metric.csv", "latency.csv") and service is None and metric is None:
        raise ValueError("请指定 service 或 metric 以缩小指标列范围")
    path = sample.ns("metrics") / file
    if not path.is_file():
        return {"available": False, "records": [], "next_offset": None}
    relative = str(path.relative_to(sample.path))
    records, count = [], 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = [col for col in (reader.fieldnames or ()) if col and col != "timestamp"
                   and (service is None or col.split("&", 1)[0] == service)
                   and (metric is None or col.partition("&")[2] == metric)]
        if columns:
            for row in reader:
                stamp = epoch(row.get("timestamp"))
                if start is not None and (stamp is None or stamp < start):
                    continue
                if end is not None and (stamp is None or stamp >= end):
                    continue
                count += 1
                if offset < count <= offset + limit:
                    records.append({"timestamp": stamp, "values": {col: metric_value(row.get(col)) for col in columns},
                                    "ref": reference(relative, reader.line_num)})
    return {"available": True, "columns": columns, "total_rows": count, "records": records,
            "next_offset": offset + limit if offset + limit < count else None}
