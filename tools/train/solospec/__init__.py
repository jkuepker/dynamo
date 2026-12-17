"""SoloSpec offline tooling (Phase T): EL loss, LiteTree scorer, ND16 SoloSpec trainer, shared-expert LoRA, rollout collector.

Nothing here is imported eagerly: `loss`/`litetree` are NumPy-first and guard `import torch`; the trainers need torch.
"""
