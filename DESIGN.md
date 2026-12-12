# Agent design (Day 5)

## Graph
```
START -> agent -> (tool call?) -> approval -> tools -> agent -> END
```
<Replace with your own diagram: draw.io, Excalidraw or Mermaid.>

## State
| Key | What it holds |
|---|---|
| messages | chat history |
| pending_action | a risky tool call waiting for approval |
| approved | set by a human to allow it |

## Tools
| Tool | What it does | Needs approval? |
|---|---|---|
| lookup_record | search the data | no |
| send_message | contacts a person | yes |

## Human approval points
<Which actions wait for a person, and why.>

## What the agent must never do
<e.g. make up prices, send without approval, share someone else's data.>
