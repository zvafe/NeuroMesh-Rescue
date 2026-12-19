"""Dark engineering palette and role/packet color mappings for the NeuroMesh Dashboard."""

from __future__ import annotations

from neuromesh.core.types import PacketType, RobotHealthState, RobotRole

BG_DARK = "#12151c"
BG_PANEL = "#1a1f2b"
BG_CARD = "#212736"
BORDER_COLOR = "#2f384d"
TEXT_PRIMARY = "#e6eaf2"
TEXT_MUTED = "#8c96ab"

# Node / Neuron colors (Spec Section 4.2)
COLOR_PORTAL = "#00e5ff"
COLOR_SCOUT = "#00e676"
COLOR_RELAY = "#ff9100"
COLOR_MULE = "#2979ff"
COLOR_IMMOBILIZED = "#ffea00"
COLOR_DISTRESS = "#ff1744"
COLOR_DEAD = "#616161"

# Pulse colors
PULSE_DATA = "#00e676"
PULSE_ALERT = "#ffab00"
PULSE_OPERATOR = "#00e5ff"


def robot_color_hex(
    health: RobotHealthState,
    role: RobotRole,
    distress_rate: float = 0.0,
    is_portal: bool = False,
) -> str:
    """Return consistent status color hex string for a robot/neuron node."""
    if is_portal:
        return COLOR_PORTAL
    if health == RobotHealthState.DEAD:
        return COLOR_DEAD
    if health == RobotHealthState.IMMOBILIZED_RELAY:
        return COLOR_IMMOBILIZED
    if distress_rate >= 0.5 or role == RobotRole.RETREAT:
        return COLOR_DISTRESS
    if role == RobotRole.RELAY:
        return COLOR_RELAY
    if role == RobotRole.MULE:
        return COLOR_MULE
    return COLOR_SCOUT


def pulse_color_hex(packet_type: PacketType) -> str:
    """Return animated spike pulse color hex string by packet type."""
    if packet_type in (PacketType.OPERATOR_HOTSPOT, PacketType.TASK_PRIORITY):
        return PULSE_OPERATOR
    if packet_type in (
        PacketType.THERMAL_DISTRESS,
        PacketType.PEER_LOST,
        PacketType.SOS_STATIC_RELAY,
    ):
        return PULSE_ALERT
    return PULSE_DATA


DARK_STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {BG_DARK};
    color: {TEXT_PRIMARY};
    font-family: 'Segoe UI', 'DejaVu Sans', sans-serif;
    font-size: 11px;
}}
QGroupBox {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER_COLOR};
    border-radius: 5px;
    margin-top: 8px;
    padding: 6px;
    font-weight: bold;
    color: {TEXT_PRIMARY};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: {COLOR_PORTAL};
}}
QPushButton {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_COLOR};
    border-radius: 4px;
    padding: 5px 8px;
}}
QPushButton:hover {{
    background-color: #2b3347;
    border-color: {COLOR_PORTAL};
}}
QPushButton:checked {{
    background-color: #163b4a;
    border-color: {COLOR_PORTAL};
    color: {COLOR_PORTAL};
}}
QComboBox, QSpinBox, QListWidget, QPlainTextEdit {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_COLOR};
    border-radius: 3px;
    padding: 3px;
}}
QProgressBar {{
    border: 1px solid {BORDER_COLOR};
    border-radius: 3px;
    background-color: {BG_CARD};
    text-align: center;
    color: {TEXT_PRIMARY};
}}
QProgressBar::chunk {{
    background-color: {COLOR_DISTRESS};
}}
QLabel {{
    background-color: transparent;
}}
"""
