"""Day 8 LLM, prompt, Pydantic schema, and tool-calling verification script.

Separates deterministic offline verification from live LLM API verification.
Never fabricates live LLM responses when credentials are unavailable, and
never creates real bookings or sends real WhatsApp messages.

Run:
    .venv\\Scripts\\python.exe test_llm.py
"""
import json
import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from app.llm import OfflineLLM, get_llm
from app.llm_agent import (
    ToolExecutionContext,
    bind_courier_tools,
    get_tool_map,
    run_tool_calling_loop,
    validate_tool_call_args,
)
from app.prompts.schemas import ShipmentDetails, build_extraction_result
from app.prompts.system import SYSTEM_PROMPT, build_chat_prompt
from app.tools import TOOLS

SAMPLE_REQUEST = (
    "Hi, I want to send a 5 kg parcel from 500001 to 110001. "
    "The package dimensions are 30 x 20 x 15 cm. COD is not required."
)


class _DeterministicSmokeLLM:
    """Offline stand-in exercising the full serviceability -> pricing tool loop."""

    def __init__(self) -> None:
        self._step = 0

    def bind_tools(self, _tools):
        return self

    def invoke(self, _messages):
        self._step += 1
        if self._step == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_pincode_serviceability",
                        "args": {"pincode": "900008"},
                        "id": "smoke_1",
                    }
                ],
            )
        if self._step == 2:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calc_shipping_rate",
                        "args": {
                            "weight_kg": 5.0,
                            "length_cm": 30.0,
                            "width_cm": 20.0,
                            "height_cm": 15.0,
                            "zone": "B",
                            "is_oda": False,
                            "cod_amount": 0.0,
                        },
                        "id": "smoke_2",
                    }
                ],
            )
        return AIMessage(content="Serviceability verified for synthetic pincode 900008 and quote generated.")


def verify_offline() -> None:
    print("=== 1. System Prompt Verification ===")
    prompt_template = build_chat_prompt()
    formatted = prompt_template.format_messages(messages=[HumanMessage(content=SAMPLE_REQUEST)])
    assert "calc_shipping_rate" in SYSTEM_PROMPT
    assert "check_pincode_serviceability" in SYSTEM_PROMPT
    print(f"Loaded SYSTEM_PROMPT ({len(SYSTEM_PROMPT)} chars), formatted {len(formatted)} messages.")

    print("\n=== 2. Pydantic Schema Verification ===")
    sample_shipment = ShipmentDetails(
        pickup_pincode="500001",
        delivery_pincode="110001",
        actual_weight_kg=5.0,
        length_cm=30.0,
        width_cm=20.0,
        height_cm=15.0,
        cod_required=False,
        cod_amount=0.0,
    )
    extraction = build_extraction_result(sample_shipment, for_booking=False)
    print(json.dumps(extraction.model_dump(), indent=2))
    print("Note: 500001 and 110001 are outside the synthetic 900001-900030 pincode dataset.")

    print("\n=== 3. Tool Registry & Schema Binding Verification ===")
    tool_map = get_tool_map(TOOLS)
    print("Registered tools:", list(tool_map.keys()))
    validated = validate_tool_call_args(tool_map["check_pincode_serviceability"], {"pincode": "900008"})
    print("Validated args example:", validated)

    print("\n=== 4. Deterministic Offline Tool-Calling Loop (Synthetic Pincode 900008) ===")
    outcome = run_tool_calling_loop(
        [HumanMessage(content="Quote 5 kg parcel 30x20x15 cm to synthetic pincode 900008, no COD.")],
        llm=_DeterministicSmokeLLM(),
        context=ToolExecutionContext(cod_amount=0.0, actual_weight_kg=5.0),
    )
    print("Loop status:", outcome["status"], "in", outcome["iterations"], "iterations")
    for item in outcome["tool_results"]:
        print(f"  Tool {item['name']} -> {json.dumps(item['output'])}")
    print("Final message:", outcome["final_message"])


def verify_live_llm() -> None:
    print("\n=== 5. Live LLM Provider Verification ===")
    load_dotenv()
    model_name = os.getenv("LLM_MODEL", "").strip()
    has_provider_key = any(
        bool(os.getenv(key, "").strip())
        for key in ("GOOGLE_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY")
    )
    if not model_name or not has_provider_key:
        print(
            "SKIPPED: Live LLM verification skipped — LLM_MODEL and/or provider API key "
            "not configured in .env. Active default model is OfflineLLM."
        )
        return

    try:
        llm = get_llm()
        if isinstance(llm, OfflineLLM):
            print("SKIPPED: Active model resolved to OfflineLLM.")
            return
        bound = bind_courier_tools(llm=llm, tools=TOOLS)
        reply = bound.invoke([
            HumanMessage(content=SAMPLE_REQUEST),
        ])
        print("Live model:", model_name)
        print("Tool calls returned:", getattr(reply, "tool_calls", []))
    except Exception as exc:
        print(f"SKIPPED/FAILED live LLM call: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    verify_offline()
    verify_live_llm()
