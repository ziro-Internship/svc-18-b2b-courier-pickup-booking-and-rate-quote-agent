"""Your agent's tools (Days 6-7). Add each new tool to TOOLS."""
from app.tools.example_tool import lookup_record, send_message
from app.tools.courier_tools import check_pincode_serviceability, search_rate_card

TOOLS = [lookup_record, send_message, check_pincode_serviceability, search_rate_card]

# Tools that change something in the real world need a human "yes" first (Day 11).
NEEDS_APPROVAL = {"send_message"}
