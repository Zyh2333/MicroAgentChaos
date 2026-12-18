"""OpenRCA's Controller, with the benchmark's dataset background and output contract."""
from contextlib import ExitStack
import json

from experiments.baselines.microcearcl_adapter import json_object
from experiments.microcearcl.rules import BOUNDARY_TYPES, contract, type_contract

from . import diagnosis_rules, executor
from .progress import log_progress, progress_stage
from .sandbox import SandboxError, SandboxedKernel


MAX_STEPS = 25  # RCA_Agent.run upstream default
SYSTEM = """You are the Administrator of a DevOps Assistant system for failure diagnosis. To solve each given issue, you should iteratively instruct an Executor to write and execute Python code for data analysis on telemetry files of target system. By analyzing the execution results, you should approximate the answer step-by-step.

There is some domain knowledge for you:

{background}

{agent}

The issue you are going to solve is:

{objective}

Solve the issue step-by-step. In each step, your response should follow the JSON format below:

{format}

Let's begin."""

FORMAT = """{
    "analysis": (Your analysis of the code execution result from Executor in the last step, with detailed reasoning of 'what have been done' and 'what can be derived'. Respond 'None' if it is the first step.),
    "completed": ("True" if you believe the issue is resolved, and an answer can be derived in the 'instruction' field. Otherwise "False"),
    "instruction": (Your instruction for the Executor to perform via code execution in the next step. Do not involve complex multi-step instruction. Keep your instruction atomic, with clear request of 'what to do' and 'how to do'. Respond a summary by yourself if you believe the issue is resolved. Respond a summary by yourself if you believe the issue is resolved. Respond a summary by yourself if you believe the issue is resolved.)
}
(DO NOT contain "```json" and "```" tags. DO contain the JSON object with the brackets "{}" only. Use '\\n' instead of an actual newline character to ensure JSON compatibility when you want to insert a line break within a string.)"""

SERVICE_OBJECTIVE = "Identify and rank the root-cause services in the observed namespace."
DOMAIN_OBJECTIVE = "Identify and rank the root-cause failure layers and types in the observed system."
FINAL_SYSTEM = """You produce the final root-cause diagnosis. Use the supplied investigation notes as evidence.
Return exactly one valid JSON object with the top-level fields specified below. Start the reply with { and end it
with }. Use double quotes for keys and strings. Put all explanation inside the specified JSON fields."""
SERVICE_FINAL = """The sole top-level key must be "service_order". Its value is an array of exact observed service
names ranked most likely first. The output has this shape:
{"service_order":["service_name"]}
When no service is supported, return {"service_order":[]}."""
DOMAIN_FINAL = """The top-level keys must be "assessments", "layer_order", "diagnoses", "causal_chain" and
"ranking_rationale". The first three values are arrays. The last two are strings.
Assess every registered layer once. Each assessment has this shape:
{"layer":"F0","state":"unknown","rule_ids":[],"evidence_ids":[],"explanation":""}
Use the short layer IDs. Set state to supported, contradicted or unknown. Supported and contradicted assessments
must cite genuine record-level evidence IDs and same-layer R and CF rule IDs, respectively. Use unknown when
coverage is insufficient. Rank only supported layers in "layer_order".
Each object in "diagnoses" has this shape:
{"layer":"F0","fault_type":"type_id","evidence_ids":[],"explanation":"..."}
Use a ranked layer and its exact type ID. Each diagnosis requires a nonempty explanation and cited observations.
These types require citations from both sides of the same compare_presence comparison: {boundary_types}.
Use empty ranking arrays when observations do not support a diagnosis."""


def background(reader, service_level):
    tools = "\n".join(f"- {tool['function']['name']}: {tool['function']['description']}"
                      for tool in reader.schemas)
    text = (
        "The Executor retrieves telemetry with these tools. Ask it to use available sources. "
        "Base comparisons on the coverage and times actually returned by the tools.\n" + tools
    )
    if service_level:
        return text
    return text + "\n\n" + contract() + "\n\n" + type_contract(qualify_labels=False)


def final_messages(objective, service_level, findings, stop_reason):
    if service_level:
        output = SERVICE_FINAL
    else:
        output = "\n\n".join((contract(), type_contract(qualify_labels=False),
                              DOMAIN_FINAL.replace("{boundary_types}", ", ".join(sorted(BOUNDARY_TYPES)))))
    observations = json.dumps({"stop_reason": stop_reason, "steps": findings}, ensure_ascii=False)
    return [
        {"role": "system", "content": f"{FINAL_SYSTEM}\n\n{objective}\n\n{output}"},
        {"role": "user", "content": f"Investigation notes and observations (JSON data):\n{observations}"},
    ]


def control_loop(reader, session, service_level):
    target = "services" if service_level else "layers_and_types"
    log_progress(session, "diagnosis", "started", target=target,
                 max_rounds=session.max_rounds, max_tool_calls=session.max_tools)
    objective = SERVICE_OBJECTIVE if service_level else DOMAIN_OBJECTIVE
    domain_knowledge = background(reader, service_level)
    prompt = [
        {"role": "system", "content": SYSTEM.format(
            objective=objective, format=FORMAT, agent=diagnosis_rules.rules, background=domain_knowledge)},
        {"role": "user", "content": "Let's begin."},
    ]
    note = {"role": "user", "content": (
        f"Continue your reasoning process for the target issue:\n\n{objective}\n\n"
        f"Follow the rules during issue solving:\n\n{diagnosis_rules.rules}\n\nResponse format:\n\n{FORMAT}")}
    history = executor.start_history(domain_knowledge)
    native = {"prediction": "", "trajectory": [], "stop_reason": "max_steps"}
    findings = []
    try:
        with ExitStack() as stack:
            kernel = None

            def get_kernel(step):
                nonlocal kernel
                if kernel is None:
                    with progress_stage(session, "sandbox_start", step=step):
                        kernel = stack.enter_context(SandboxedKernel())
                return kernel

            for step in range(1, MAX_STEPS + 1):
                with progress_stage(session, "controller", step=step) as progress:
                    response = session.complete("openrca_controller", [*prompt, note], reserve=1,
                                                enforce_round_budget=True, optional=True)
                    if response is None:
                        native["stop_reason"] = progress["status"] = "round_budget_exhausted"
                        break
                    content = response.get("content") or ""
                    prompt.append({"role": "assistant", "content": content})
                    action = json_object(content)
                    completed, instruction = action.get("completed"), action.get("instruction")
                    if (not isinstance(action.get("analysis"), str) or not isinstance(instruction, str)
                            or type(completed) is not bool and completed not in ("True", "False")):
                        progress["status"] = "invalid_response"
                        prompt.append({"role": "user", "content": "Return the requested Controller JSON object."})
                        continue
                    finding = {"step": step, "controller_assessment": action["analysis"]}
                    findings.append(finding)
                    if completed is True or completed == "True":
                        finding["controller_conclusion"] = instruction
                        native["stop_reason"] = "controller_completed"
                        break
                    progress["status"] = "instruction_ready"
                observation = executor.execute_act(instruction, history, reader, session, get_kernel, step=step)
                native["trajectory"].append({"step": step, "instruction": instruction, **observation})
                finding["executor_status"] = observation["status"]
                if observation["status"] == "round_budget_exhausted":
                    native["stop_reason"] = observation["status"]
                    break
                if observation["status"] == "completed":
                    detail = session.limit_text(observation["summary"] + "\n\nPython output:\n" +
                                                observation["cells"][-1]["result"])
                    finding["executor_observation"] = detail
                else:
                    detail = "The Executor could not execute the instruction. Provide a new instruction."
                prompt.append({"role": "user", "content": detail})

            with progress_stage(session, "final_summary", stop_reason=native["stop_reason"]) as progress:
                messages = final_messages(objective, service_level, findings, native["stop_reason"])
                response = session.complete("openrca_final", messages, enforce_round_budget=True)
                native["prediction"] = response.get("content") or ""
                progress["response_chars"] = len(native["prediction"])
    except SandboxError as exc:
        native["stop_reason"] = "sandbox_error"
        native["sandbox_error"] = str(exc)
        session.emit("openrca_sandbox_error", {"message": str(exc)})
    return native
