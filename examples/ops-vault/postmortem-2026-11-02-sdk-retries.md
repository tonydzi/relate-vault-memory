---
title: "Postmortem: SDK retry storm (2026-11-02)"
type: postmortem
date: 2026-11-02
synthetic: true
---
The SDK backs off at 40 requests per second because it was tuned to [[decision-2026-06-18-rate-limit]]. Action item for [[person-tomas-reyes|Tomas Reyes]]: retune.
