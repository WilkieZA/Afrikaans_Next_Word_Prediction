#!/bin/bash
# Afrikaans Next-Word Prediction Demo Launcher
# Author: Louis Wilkinson (25948873)
# BDatSci Research Project 2025

echo "Starting Afrikaans Next-Word Prediction Demo..."

# Check if virtual environment exists and activate it
if [ -d "../.venv" ]; then
    source ../.venv/bin/activate
elif [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Run the demo
python demo.py
