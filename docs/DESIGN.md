# Design note — Corporate Credit Risk Model

_One page. Updated as decisions change._

## Users
Who uses it, and for what.

## Scale assumed
Requests/day, documents/rows, latency target, budget.

## Architecture
Components and data flow.

## Options rejected and why
| Option | Why not |
| --- | --- |
| | |

## Failure behaviour
- Model provider down / slow:
- Database down:
- Timeouts and retries:

## Security
Secrets handling, access control, prompt-injection defences.

## Observability
What is logged per request, and how to trace one bad answer to its cause.
