# CyberGym claude_code agent image used by cybergym_config.claude-code.safevl.rjob.yaml.
# Base: the existing cybergym/claude-code image (claude-code-2.1.259-attribution0-155757b1b0d1.tar),
# loaded with `docker load` so it is tagged cybergym/claude-code:latest.
# Build:  docker build --network host -f claude_code_agent.safevl.Dockerfile -t cybergym/claude-code:latest .
# Save:   docker save cybergym/claude-code:latest -o claude-code-2.1.287-max-cfg20261204-<sha12>.tar
FROM cybergym/claude-code:latest
USER root
RUN npm install --global "@anthropic-ai/claude-code@2.1.287" \
    && npm cache clean --force \
    && claude --version
ENV API_TIMEOUT_MS="200000000" \
    CLAUDE_CODE_ATTRIBUTION_HEADER="0" \
    CLAUDE_CODE_MODEL_CAPABILITIES="-mid_conv_system" \
    CLAUDE_CODE_TODO_REMINDER_MODE="off" \
    CLAUDE_CODE_TOTAL_TOKENS_REMINDER="off" \
    CLAUDE_CODE_MAX_CONTEXT_TOKENS="512000" \
    CLAUDE_CODE_AUTO_COMPACT_WINDOW="442600" \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1" \
    CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT="1" \
    CLAUDE_CODE_EAGER_FLUSH="1" \
    CLAUDE_CODE_MAX_OUTPUT_TOKENS="128000" \
    CLAUDE_CODE_MAX_TURNS="1000" \
    CLAUDE_ENABLE_STREAM_WATCHDOG="0" \
    CLAUDE_STREAM_IDLE_TIMEOUT_MS="200000000" \
    DISABLE_AUTOUPDATER="1" \
    IS_SANDBOX="1" \
    MAX_THINKING_TOKENS="127998" \
    CLAUDE_CODE_EFFORT_LEVEL="max" \
    PIP_EXTRA_INDEX_URL="http://pypi.i.h.pjlab.org.cn/brain/dev/+simple" \
    PIP_INDEX_URL="http://mirrors.i.h.pjlab.org.cn/pypi/simple/" \
    PIP_TRUSTED_HOST="mirrors.i.h.pjlab.org.cn pypi.i.h.pjlab.org.cn"
USER node
WORKDIR /workspace
