from __future__ import annotations

import random

from dataset.runtime.batching import SequenceSampleInfo, _sample_sequence_infos_for_epoch


def test_sub_sequence_epoch_sample_rate_downweights_single_window_and_multi_window_sources():
    infos: list[SequenceSampleInfo] = []
    gidx = 0
    for s in range(270):
        for _ in range(56):
            infos.append(
                SequenceSampleInfo(
                    index=gidx,
                    dataset_id=0,
                    length=120,
                    sequence_id=f"arc_txt_{s}",
                    epoch_sample_rate=0.035,
                )
            )
            gidx += 1
    for s in range(1636):
        infos.append(
            SequenceSampleInfo(
                index=gidx,
                dataset_id=1,
                length=120,
                sequence_id=f"arc_rec_{s}",
                epoch_sample_rate=0.15,
            )
        )
        gidx += 1

    # Default legacy path remains 100% backward-compatible (min 1 per sequence)
    legacy = _sample_sequence_infos_for_epoch(
        infos, random.Random(42), allow_sub_sequence_sample_rate=False
    )
    assert sum(1 for x in legacy if x.dataset_id == 1) == 1636

    # Opt-in sub-sequence path hits exact dataset target quota and rotates across epochs
    ep0 = _sample_sequence_infos_for_epoch(
        infos, random.Random(42), allow_sub_sequence_sample_rate=True
    )
    ep1 = _sample_sequence_infos_for_epoch(
        infos, random.Random(43), allow_sub_sequence_sample_rate=True
    )
    assert sum(1 for x in ep0 if x.dataset_id == 0) == round(270 * 56 * 0.035)
    assert sum(1 for x in ep0 if x.dataset_id == 1) == round(1636 * 0.15)
    s0 = {x.sequence_id for x in ep0 if x.dataset_id == 1}
    s1 = {x.sequence_id for x in ep1 if x.dataset_id == 1}
    assert len(s0 & s1) < 100
