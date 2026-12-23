"""Your agent's tools (Days 6-7). Add each new tool to TOOLS."""
from app.tools.booking import book_pickup
from app.tools.courier_tools import search_rate_card
from app.tools.example_tool import lookup_record, send_message
from app.tools.messaging import send_whatsapp_template
from app.tools.policy import search_policy
from app.tools.pricing import calc_shipping_rate
from app.tools.serviceability import check_pincode_serviceability

TOOLS = [
    lookup_record,
    send_message,
    check_pincode_serviceability,
    calc_shipping_rate,
    search_rate_card,
    search_policy,
    book_pickup,
    send_whatsapp_template,
]

# Tools that change something in the real world need a human "yes" first (Day 11).
NEEDS_APPROVAL = {"send_message"}
