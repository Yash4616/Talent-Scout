# Phase 0 model probe results

| provider:model | test | pass | latency s | detail |
|---|---|---|---|---|
| groq:openai/gpt-oss-120b | tool_calling | PASS | 0.7 | [{'name': 'search_jobs', 'args': {'country': 'us', 'what': 'software engineer', 'where': 'Austin'}, 'id': 'fc_1b0503ac-525c-4c53-8d80-2f49ad96a03c', 'type': 'tool_call'}] |
| groq:openai/gpt-oss-120b | structured_function_calling | PASS | 0.8 | ParsedRequest(role='Engineer', city=None, region='Texas', seniority='Senior', is_ambiguous=False, ambiguity_reasons=[]) |
| groq:openai/gpt-oss-120b | structured_json_schema | PASS | 0.7 | ParsedRequest(role='Senior Engineer', city=None, region='Texas', seniority='senior', is_ambiguous=False, ambiguity_reasons=[]) |
| groq:openai/gpt-oss-20b | tool_calling | PASS | 0.7 | [{'name': 'search_jobs', 'args': {'country': 'us', 'max_days_old': 30, 'what': 'software engineer', 'where': 'Austin'}, 'id': 'fc_dd7c6024-ed84-47de-89f2-6725f84e5293', 'type': 'tool_call'}] |
| groq:openai/gpt-oss-20b | structured_function_calling | PASS | 0.6 | ParsedRequest(role='Senior Engineer', city=None, region='Texas', seniority='Senior', is_ambiguous=False, ambiguity_reasons=[]) |
| groq:openai/gpt-oss-20b | structured_json_schema | PASS | 0.7 | ParsedRequest(role='Senior Engineer', city=None, region='Texas', seniority='senior', is_ambiguous=False, ambiguity_reasons=[]) |
| groq:qwen/qwen3.8-27b | tool_calling | PASS | 0.6 | [{'name': 'search_jobs', 'args': {'country': 'us', 'max_days_old': 30, 'what': 'software engineer', 'where': 'Austin'}, 'id': '6akbavww2', 'type': 'tool_call'}] |
| groq:qwen/qwen3.8-27b | structured_function_calling | FAIL | 0.4 | BadRequestError: Error code: 400 - {'error': {'message': "tool call validation failed: attempted to call tool 'P parsedRequest' which was not in request.tools", 'type': 'invalid_request_error', 'code': 'tool_use_faile |
| groq:qwen/qwen3.8-27b | structured_json_schema | FAIL | 0.3 | OutputParserException: Failed to parse ParsedRequest from completion {"job_title": "Senior Engineer", "location": "Texas"}. Got: 6 validation errors for ParsedRequest
role
  Field required [type=missing, input_value={'job_t |
| openrouter:google/gemma-4-31b-it:free | tool_calling | FAIL | 1.3 | OpenAIRateLimitError: Error code: 429 - Provider returned error |
| openrouter:google/gemma-4-31b-it:free | structured_function_calling | FAIL | 0.8 | OpenAIRateLimitError: Error code: 429 - Provider returned error |
| openrouter:google/gemma-4-31b-it:free | structured_json_schema | FAIL | 0.7 | OpenAIRateLimitError: Error code: 429 - Provider returned error |
| openrouter:nvidia/nemotron-3.5-lightning:free | tool_calling | PASS | 1.1 | [{'name': 'search_jobs', 'args': {'what': 'software engineer', 'where': 'Austin', 'country': 'us', 'max_days_old': 30}, 'id': 'call-2a092857-92f9-4ce7-a753-269e19d8a719', 'type': 'tool_call'}] |
| openrouter:nvidia/nemotron-3.5-lightning:free | structured_function_calling | PASS | 2.4 | ParsedRequest(role='Senior Engineer', city='None', region='Texas', seniority='senior', is_ambiguous=False, ambiguity_reasons=[]) |
| openrouter:nvidia/nemotron-3.5-lightning:free | structured_json_schema | PASS | 4.2 | ParsedRequest(role='Senior Engineer', city='Texas', region='Texas', seniority='Senior', is_ambiguous=True, ambiguity_reasons=['Texas is a state, not a city; location specificity may need city or metro |
| openrouter:nvidia/nemotron-3-ultra-550b-a55b:free | tool_calling | PASS | 5.2 | [{'name': 'search_jobs', 'args': {'what': 'software engineer', 'where': 'Austin', 'country': 'us', 'max_days_old': 30}, 'id': 'call-4142d9b4-a7a5-4ea9-a17f-e6ad54e499db', 'type': 'tool_call'}] |
| openrouter:nvidia/nemotron-3-ultra-550b-a55b:free | structured_function_calling | PASS | 11.8 | ParsedRequest(role='Senior Engineer', city=None, region='Texas', seniority='senior', is_ambiguous=True, ambiguity_reasons=['Role does not specify engineering discipline (e.g., software, mechanical, el |
| openrouter:nvidia/nemotron-3-ultra-550b-a55b:free | structured_json_schema | PASS | 3.9 | ParsedRequest(role='Senior Engineer', city=None, region='Texas', seniority='Senior', is_ambiguous=True, ambiguity_reasons=['Texas is a state, not a city; specific location (e.g., Austin, Dallas, Houst |
| nvidia:moonshotai/kimi-k3.1-pro | tool_calling | PASS | 211.7 | [{'name': 'search_jobs', 'args': {'what': 'software engineer', 'where': 'Austin', 'country': 'us', 'max_days_old': 30}, 'id': 'call-6552b5f5-f2c9-42e8-8e56-a5932de557c5', 'type': 'tool_call'}] |
| nvidia:moonshotai/kimi-k3.1-pro | structured_function_calling | PASS | 109.6 | ParsedRequest(role='Engineer', city=None, region='Texas', seniority='senior', is_ambiguous=True, ambiguity_reasons=['Engineering discipline is not specified (e.g., software, mechanical, electrical).', |
| nvidia:moonshotai/kimi-k3.1-pro | structured_json_schema | PASS | 15.2 | ParsedRequest(role='Engineer', city=None, region='Texas', seniority='senior', is_ambiguous=False, ambiguity_reasons=[]) |
| nvidia:mistralai/mistral-large-4-1t-a52b | tool_calling | PASS | 10.3 | [{'name': 'search_jobs', 'args': {'what': 'software engineer', 'where': 'Austin', 'country': 'us', 'max_days_old': 30}, 'id': 'a7603987e', 'type': 'tool_call'}] |
| nvidia:mistralai/mistral-large-4-1t-a52b | structured_function_calling | PASS | 69.9 | ParsedRequest(role='Senior Engineer', city=None, region='Texas', seniority='senior', is_ambiguous=False, ambiguity_reasons=[]) |
| nvidia:mistralai/mistral-large-4-1t-a52b | structured_json_schema | PASS | 23.6 | ParsedRequest(role='Senior Engineer', city=None, region='Texas', seniority='senior', is_ambiguous=False, ambiguity_reasons=[]) |
| nvidia:z-ai/glm-5.3-flash | tool_calling | PASS | 83.0 | [{'name': 'search_jobs', 'args': {'what': 'software engineer', 'where': 'Austin', 'country': 'us', 'max_days_old': 30}, 'id': 'call-a7f9db54-9fb0-4188-ade6-25eb05e8fb02', 'type': 'tool_call'}] |
| nvidia:z-ai/glm-5.3-flash | structured_function_calling | PASS | 111.2 | ParsedRequest(role='Engineer', city=None, region='Texas', seniority='senior', is_ambiguous=True, ambiguity_reasons=["Role 'Engineer' is generic — no discipline specified (software, mechanical, electri |
| nvidia:z-ai/glm-5.3-flash | structured_json_schema | PASS | 111.0 | ParsedRequest(role='Senior Engineer', city='Texas', region='TX', seniority='senior', is_ambiguous=True, ambiguity_reasons=["'Texas' is a state, not a city — could mean Austin, Dallas, Houston, San Ant |
| nvidia:nvidia/nemotron-3.5-lightning-30b-a3b | tool_calling | PASS | 1.1 | [{'name': 'search_jobs', 'args': {'what': 'software engineer', 'where': 'Austin', 'country': 'us'}, 'id': 'call-2d4f71a9-c02d-44dc-8b0f-bc5e17599167', 'type': 'tool_call'}] |
| nvidia:nvidia/nemotron-3.5-lightning-30b-a3b | structured_function_calling | PASS | 1.7 | ParsedRequest(role='Senior Engineer', city='None', region='Texas', seniority='senior', is_ambiguous=False, ambiguity_reasons=[]) |
| nvidia:nvidia/nemotron-3.5-lightning-30b-a3b | structured_json_schema | PASS | 344.6 | ParsedRequest(role='Senior Engineer', city=None, region='Texas', seniority='Senior', is_ambiguous=False, ambiguity_reasons=[]) |
