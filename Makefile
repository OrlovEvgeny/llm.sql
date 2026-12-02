LOAD_MODELS := qwen3 Qwen3-0.6B
TARGETS := up down load generate $(LOAD_MODELS)
.PHONY: $(TARGETS)

ifneq ($(filter load $(LOAD_MODELS),$(MAKECMDGOALS)),)
UNKNOWN_TARGETS := $(filter-out $(TARGETS),$(MAKECMDGOALS))
ifneq ($(UNKNOWN_TARGETS),)
$(error Unknown target $(UNKNOWN_TARGETS). Supported models: $(LOAD_MODELS))
endif
endif

SHELL := /bin/bash
CH := docker compose exec -T clickhouse clickhouse-client
MAX_TOKENS ?= 16
CHAT ?= 0
MODEL ?= qwen3
export MAX_TOKENS CHAT MODEL
override QWEN_SQL_PROMPT := $(value PROMPT)
export QWEN_SQL_PROMPT
PROMPT_INPUT := --external --file=- --name=_qwen_prompt --structure='blob String' --format=RawBLOB

up:
	docker compose up -d --wait

down:
	docker compose down

# The queries generate each /tmp script before the client reads it.
load:
	$(CH) --queries-file /llm.sql \
		/tmp/qwen3_fetch_shards.sql /tmp/qwen3_plan_headers.sql \
		/tmp/qwen3_fetch_header_ranges.sql /tmp/qwen3_fetch_header.sql \
		/tmp/qwen3_plan_weights.sql /tmp/qwen3_fetch_weights.sql /tmp/qwen3_finalize_model.sql

$(LOAD_MODELS): load

generate:
	@$(CH) --database=qwen3 --param_model="$$MODEL" --param_max_tokens="$$MAX_TOKENS" --param_chat="$$CHAT" \
		-q 'WITH (SELECT left(blob, length(blob) - 1) FROM _qwen_prompt) AS input SELECT * FROM llm_generate_result(model = {model:String}, prompt = input, max_tokens = {max_tokens:UInt32}, chat = {chat:Bool}) FORMAT Vertical' \
		$(PROMPT_INPUT) <<< "$$QWEN_SQL_PROMPT"
