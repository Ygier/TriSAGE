"""Patch-wise cosine responses and signed dual-view evidence (Eqs. 9–12)."""

import torch
import torch.nn.functional as F

EVIDENCE_FIELDS = (
    "gen_strength", "gen_coverage", "gen_entropy",
    "int_strength", "int_coverage", "int_entropy",
    "diff_mean", "diff_topk", "diff_max",
)


def response_evidence(gen_response, int_response, topk=5, coverage_threshold=0.2):
    """Summarize [batch, patches] responses; differential statistics retain sign."""
    if gen_response.ndim != 2 or gen_response.shape != int_response.shape or gen_response.shape[1] == 0:
        raise ValueError("Expected matching nonempty [batch, patches] response fields.")
    if topk < 1 or not torch.isfinite(gen_response).all() or not torch.isfinite(int_response).all():
        raise ValueError("Responses must be finite and topk must be positive.")

    def summarize(response):
        probability = response.softmax(-1)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1)
        return [response.mean(-1), (response > coverage_threshold).float().mean(-1), entropy]

    difference = int_response - gen_response
    differential = [difference.mean(-1), difference.topk(min(topk, difference.shape[-1]), dim=-1).values.mean(-1), difference.max(-1).values]
    return torch.stack(summarize(gen_response) + summarize(int_response) + differential, -1)


def patch_evidence(patches, gen_text, int_text, topk=5, coverage_threshold=0.2):
    """Inputs are projected into the same CLIP space, independently of BGE."""
    if patches.ndim != 3 or gen_text.shape != int_text.shape or gen_text.shape != (patches.shape[0], patches.shape[-1]):
        raise ValueError("Expected patches [B,P,D] and two text views [B,D] in the CLIP space.")
    patches = F.normalize(patches, dim=-1)
    gen_response = (patches * F.normalize(gen_text, dim=-1).unsqueeze(1)).sum(-1)
    int_response = (patches * F.normalize(int_text, dim=-1).unsqueeze(1)).sum(-1)
    return response_evidence(gen_response, int_response, topk, coverage_threshold)
