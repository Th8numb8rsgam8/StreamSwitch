#!/usr/bin/bash

uv run nuitka \
	--standalone \
	--onefile \
	--remove-output \
	--follow-imports \
	--no-prefer-source-code \
	real_time_switch.py
