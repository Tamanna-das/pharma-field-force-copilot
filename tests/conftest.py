# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
import os
# Tests must be deterministic, free and offline -> always fake mode, whatever .env says.
os.environ["LLM_MODEL"] = "fake"
os.environ["JUDGE_MODEL"] = "fake"
