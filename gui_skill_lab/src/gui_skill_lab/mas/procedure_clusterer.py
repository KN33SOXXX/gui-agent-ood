"""Procedure clusterer — groups segments by procedure type, action pattern, platform."""

import logging
from collections import defaultdict
from gui_skill_lab.mas.base_agent import HeuristicAgent
from gui_skill_lab.schemas.segment import ProceduralSegment
from gui_skill_lab.schemas.procedure import ProcedureCluster
from gui_skill_lab.utils.hashing import hash_text

logger = logging.getLogger(__name__)


class ProcedureClusterer(HeuristicAgent):
    name = "procedure_clusterer"

    def __init__(self, min_cluster_size: int = 2, enable_cross_source_alignment: bool = True):
        self.min_cluster_size = min_cluster_size
        self.cross_source = enable_cross_source_alignment

    def run(self, segments: list[ProceduralSegment]) -> list[ProcedureCluster]:
        clusters = []

        # ponytail: group by segment_type + action_pattern prefix (first 2 actions)
        groups = defaultdict(list)
        for seg in segments:
            key = self._cluster_key(seg)
            groups[key].append(seg)

        for key, group in groups.items():
            if len(group) < self.min_cluster_size:
                continue

            # cross-source alignment: if enabled, same key groups desktop + web
            obj = self._build_cluster(key, group)
            clusters.append(obj)

        logger.info(f"Clusterer: {len(segments)} segments -> {len(clusters)} clusters")
        return clusters

    def _cluster_key(self, seg: ProceduralSegment) -> str:
        # ponytail: group solely by segment_type so same procedure type merges
        # across different action patterns and platforms
        seg_type = seg.segment_type or "unknown"
        if self.cross_source:
            return seg_type
        return f"{seg_type}:{seg.platform}"

    def _build_cluster(self, key: str, segments: list[ProceduralSegment]) -> ProcedureCluster:
        cid = hash_text(key + "_".join(s.segment_id for s in segments[:5]))
        platforms = list(set(s.platform for s in segments))
        datasets = list(set(s.dataset for s in segments))
        apps = [s.metadata.get("trajectory_app", "") for s in segments if s.metadata.get("trajectory_app")]
        websites = [s.metadata.get("trajectory_website", "") for s in segments if s.metadata.get("trajectory_website")]

        segment_ids = [s.segment_id for s in segments]
        # ponytail: pick top-3 as representative
        representative = segment_ids[:3]

        return ProcedureCluster(
            cluster_id=cid,
            procedure_type=segments[0].segment_type or "unknown",
            platforms=platforms,
            domains=[],
            apps=apps,
            websites=websites,
            segment_ids=segment_ids,
            representative_segment_ids=representative,
            metadata={"cluster_key": key, "num_segments": len(segments),
                      "datasets": datasets},
        )
