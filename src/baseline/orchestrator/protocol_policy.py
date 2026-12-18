"""One resolver for the closed-loop reporting protocol.

``paper_strict`` is a claim about *what ran*: Algorithm 1 of the paper, in which
the Assessor scores the candidates, exactly one is selected, the Identifier
verifies that one, and a failed round restores the snapshot it started from.
Every switch that can change that decision path is therefore a contradiction
under strict, and it must be resolved in one place.

Two resolvers used to overlap: the loop raised on some contradictions while the
benchmark report silently rewrote others, so a run could be labelled
``paper_strict`` while taking the engineering path -- ``with_rollback: false``
falls through to ``keep_rejected`` and advances the accepted state on a failed
verification. Both callers now use :func:`resolve_protocol`; an impossible
combination raises :class:`ProtocolConfigError` in both, and the resolved values
are recorded so a reader does not have to re-derive them from defaults.
"""

PROTOCOLS = ("paper_strict", "engineering")
EXECUTION_MODES = ("reflection", "linear")


class ProtocolConfigError(ValueError):
    """A protocol claim contradicted by the switches that would run."""


def resolve_protocol(router_cfg, *, acceptance, assessor_cfg=None):
    """Resolve the protocol and the switches that define it, or refuse.

    ``engineering`` keeps the local extensions: verify in rank order and
    recover a rejected candidate that is strictly better on the same instrument.
    ``paper_strict`` disables those two. Ar rerouting a failed round is *not* an
    extension -- Algorithm 1 has it -- so strict keeps ``with_reschedule`` on and
    refuses a config that turns it off. The returned record is the authority:
    callers must write it back rather than re-deriving defaults of their own.
    """
    router_cfg = router_cfg or {}
    protocol = router_cfg.get("protocol", "engineering")
    if protocol not in PROTOCOLS:
        raise ProtocolConfigError(
            f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    execution_mode = router_cfg.get("execution_mode", "reflection")
    if execution_mode not in EXECUTION_MODES:
        raise ProtocolConfigError(
            f"execution_mode must be one of {EXECUTION_MODES}, got {execution_mode!r}")
    resolved = {
        "protocol": protocol,
        "acceptance": acceptance,
        "execution_mode": execution_mode,
        "with_rollback": bool(router_cfg.get("with_rollback", True)),
        "with_reschedule": bool(router_cfg.get("with_reschedule", True)),
        "rollback_recovers_best": bool(router_cfg.get("rollback_recovers_best", True)),
    }
    if protocol != "paper_strict":
        return resolved
    if acceptance != "identifier":
        raise ProtocolConfigError(
            "paper_strict verifies with the Identifier (Ai); acceptance must be "
            "'identifier'")
    if execution_mode == "linear":
        raise ProtocolConfigError(
            "paper_strict needs the reflection path, where Ar reroutes a failed "
            "task; execution_mode: linear never reroutes")
    if router_cfg.get("with_rollback") is False:
        raise ProtocolConfigError(
            "paper_strict has no 'keep the rejected candidate' step; a failed "
            "round must restore the snapshot (with_rollback: true)")
    if router_cfg.get("rollback_recovers_best") is True:
        raise ProtocolConfigError(
            "paper_strict has no 'keep the best rejected candidate' step; set "
            "rollback_recovers_best: false")
    if assessor_cfg is not None:
        from baseline.agents.assessor import VIDEO_MOS_TYPES
        if assessor_cfg.get("type") not in VIDEO_MOS_TYPES:
            # The legacy IQA branch gates on the Assessor's band alone and never
            # asks the Identifier to verify the selection. Under a strict label
            # that is the wrong algorithm, whatever the result says.
            raise ProtocolConfigError(
                "paper_strict ranks candidates with the Assessor's video-MOS "
                f"head; assessor type {assessor_cfg.get('type')!r} takes the "
                "legacy band-only path")
    if router_cfg.get("with_reschedule") is False:
        # Algorithm 1 step 5 reroutes a failed round. A strict run that cannot
        # reroute is a different algorithm under the same label, so refuse it
        # rather than quietly running one round per task.
        raise ProtocolConfigError(
            "paper_strict reroutes a failed round (Algorithm 1: Ar); set "
            "with_reschedule: true")
    resolved.update(execution_mode="reflection", with_rollback=True,
                    rollback_recovers_best=False, with_reschedule=True)
    resolved["paper_algorithm_1"] = {
        "select": "the Assessor scores candidates; SelectBest returns exactly one",
        "verify": "the Identifier checks the single selected candidate",
        "on_failure": ("the snapshot is kept and Ar reroutes the failed task "
                       "(with_reschedule); one candidate is verified per round"),
        "local_extensions_disabled": ["rank_order_verification",
                                      "rollback_recovers_best", "failure_cache"],
    }
    return resolved
