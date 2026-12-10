---
name: promote-model
description: Promote a trained model version to production or canary only after the evaluation gate passes
---
1. Train the candidate on the agreed training split and score it on the FIXED evaluation set (seed 999, 1000 rows).
2. Record `eval_accuracy` in the registry metadata. Never edit a registered version.
3. Promote to production only if `eval_accuracy` >= 0.85 and is no more than 2 points below the current production version.
4. Route new versions as a canary first (5 to 10 percent). Watch `/metrics` for errors and `/drift` for feature shift.
5. Roll back by calling `/admin/rollback` if the canary error rate exceeds 5 percent over at least 20 requests. The service also does this automatically.
6. Every stage change is appended to the audit history with the actor and reason.
