---
name: extract-invoice
description: Extract vendor, invoice number, date, currency and total from invoice text
---
Output JSON only with keys `vendor`, `invoice_number`, `date` (YYYY-MM-DD), `currency` (3-letter ISO code), `total` (number).

- Use the document's own values. Never guess a missing field.
- Map `$` to USD, `€` to EUR, `£` to GBP when no code is printed.
- If the text is not an invoice, reply with `{}`. The worker then dead-letters the job.
- Output that fails schema validation is discarded and the rules extractor runs instead.
