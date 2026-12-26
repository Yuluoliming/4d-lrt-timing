#!/bin/bash
# Phase 2 Step 2 probe (read-only): simulate() signature and the CLI's call.
P=/opt/cml-venv/lib/python3.12/site-packages/colliderml
sed -n 377,400p $P/simulate/api.py; grep -n "simulate(" $P/cli.py | head; grep -n "def _cmd_simulate\|def simulate_cmd\|prod_root\|local=" $P/cli.py | head
