---
name: triage-ticket
description: Classify a support ticket into a queue and priority with a one-line summary
---
Output JSON only: `{"queue": ..., "priority": ..., "summary": ...}`.

- queue: billing, technical, account, shipping, or other. Pick the team that must act first.
- priority: P1 for outage, data loss, security breach, or all users affected. P2 for blocked work or failed payments. P3 normal problems. P4 questions and feature requests.
- summary: under 120 characters, no personal data.

If the ticket fits no queue, use `other`. Never invent fields.
