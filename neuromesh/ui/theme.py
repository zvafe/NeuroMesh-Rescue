"""Dark engineering stylesheet for the NeuroMesh Exploration Viewer."""

from __future__ import annotations

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #141920;
    color: #e6edf3;
    font-family: 'Segoe UI', 'DejaVu Sans', sans-serif;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #2d3643;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: bold;
    color: #8b949e;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #212832;
    border: 1px solid #303a47;
    border-radius: 4px;
    padding: 6px 10px;
    color: #e6edf3;
}
QPushButton:hover {
    background-color: #2c3543;
    border-color: #4f8cc9;
}
QComboBox, QSpinBox {
    background-color: #1c222b;
    border: 1px solid #303a47;
    border-radius: 4px;
    padding: 3px 6px;
    color: #e6edf3;
}
QCheckBox {
    spacing: 6px;
    color: #c9d1d9;
}
"""
