---
name: grounded-answer
description: Answer questions only from retrieved document context and cite chunk ids
---
1. Retrieve the top-k chunks for the question across all healthy shards.
2. If no chunk contains the answer, reply exactly: "I don't know based on the provided documents."
3. Otherwise answer in one or two sentences, copying facts from the context.
4. Cite every fact as [doc#chunk]. Never cite a chunk that was not retrieved.
5. If `degraded` is true, tell the user some shards were unavailable and the answer may be incomplete.
