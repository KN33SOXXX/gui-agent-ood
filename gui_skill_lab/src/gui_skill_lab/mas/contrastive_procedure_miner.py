"""Contrastive procedure miner — builds positive pairs and negative examples."""

import logging
import random
from gui_skill_lab.mas.base_agent import HeuristicAgent
from gui_skill_lab.schemas.procedure import ProcedureCluster
from gui_skill_lab.schemas.segment import ProceduralSegment

logger = logging.getLogger(__name__)


class ContrastiveProcedureMiner(HeuristicAgent):
    name = "contrastive_procedure_miner"

    def __init__(self, enable_positive_pairs: bool = True,
                 enable_weak_negatives: bool = True,
                 enable_hard_negatives: bool = True,
                 random_seed: int = 42):
        self.enable_positive = enable_positive_pairs
        self.enable_weak = enable_weak_negatives
        self.enable_hard = enable_hard_negatives
        self.rng = random.Random(random_seed)

    def run(self, clusters: list[ProcedureCluster],
            all_segments: list[ProceduralSegment]) -> list[ProcedureCluster]:
        segment_map = {s.segment_id: s for s in all_segments}

        for cluster in clusters:
            sids = cluster.segment_ids

            # positive pairs: pairwise within same cluster
            if self.enable_positive and len(sids) >= 2:
                cluster.positive_pairs = self._build_positive_pairs(sids)

            # weak negatives: segments from different procedure types
            if self.enable_weak:
                cluster.weak_negative_ids = self._find_weak_negatives(cluster, all_segments)

            # hard negatives: same action pattern prefix but different segment type
            if self.enable_hard:
                cluster.hard_negative_ids = self._find_hard_negatives(cluster, all_segments)

            # failure risks
            cluster.failure_risk_notes = self._identify_failure_risks(cluster, segment_map)

        logger.info(f"ContrastiveMiner: enriched {len(clusters)} clusters")
        return clusters

    def _build_positive_pairs(self, sids: list[str]) -> list[tuple[str, str]]:
        pairs = []
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                pairs.append((sids[i], sids[j]))
        # ponytail: cap to avoid explosion
        return pairs[:20]

    def _find_weak_negatives(self, cluster: ProcedureCluster,
                             all_segments: list[ProceduralSegment]) -> list[str]:
        my_type = cluster.procedure_type
        candidates = [s for s in all_segments
                      if s.segment_type != my_type and s.segment_id not in cluster.segment_ids]
        if not candidates:
            return []
        picked = self.rng.sample(candidates, min(5, len(candidates)))
        return [s.segment_id for s in picked]

    def _find_hard_negatives(self, cluster: ProcedureCluster,
                             all_segments: list[ProceduralSegment]) -> list[str]:
        # ponytail: hard negative = same action pattern but different type
        pat_prefix = "_".join(cluster.procedure_type.split("_")[:1]) if cluster.procedure_type else ""
        candidates = [
            s for s in all_segments
            if s.segment_type != cluster.procedure_type
            and s.segment_id not in cluster.segment_ids
            and s.action_pattern
            and any(ap in cluster.procedure_type for ap in s.action_pattern)
        ]
        if not candidates:
            # fallback: any different type with similar platform
            candidates = [
                s for s in all_segments
                if s.platform in cluster.platforms
                and s.segment_id not in cluster.segment_ids
            ][:5]
        return [s.segment_id for s in candidates[:5]]

    def _identify_failure_risks(self, cluster: ProcedureCluster,
                                seg_map: dict[str, ProceduralSegment]) -> list[str]:
        risks = []
        segs = [seg_map[sid] for sid in cluster.segment_ids if sid in seg_map]
        if not segs:
            return ["no_representative_segments"]

        # ponytail: check common risks heuristically
        action_patterns = [tuple(s.action_pattern) for s in segs if s.action_pattern]
        if len(set(action_patterns)) == 1 and len(segs) > 2:
            risks.append("over_specific_replay: all segments have identical action pattern")
        if any(len(s.action_pattern) <= 2 for s in segs):
            risks.append("shallow_procedure: too few steps for robust skill")
        if len(cluster.platforms) > 1:
            risks.append("cross_platform_generalization: verify transfer validity")
        return risks
