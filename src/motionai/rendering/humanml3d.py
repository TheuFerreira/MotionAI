"""HumanML3D skeleton definition used by MoMask outputs."""

HUMANML3D_KINEMATIC_CHAINS: tuple[tuple[int, ...], ...] = (
    (0, 2, 5, 8, 11),
    (0, 1, 4, 7, 10),
    (0, 3, 6, 9, 12, 15),
    (9, 14, 17, 19, 21),
    (9, 13, 16, 18, 20),
)

HUMANML3D_CHAIN_COLORS: tuple[str, ...] = (
    "#ef4444",
    "#3b82f6",
    "#111827",
    "#f97316",
    "#14b8a6",
)

