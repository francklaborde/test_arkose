# Graph Report - test_arkose  (2026-12-20)

## Corpus Check
- Corpus is ~19,707 words - fits in a single context window. You may not need a graph.

## Summary
- 435 nodes · 778 edges · 25 communities (10 shown, 15 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 51 edges (avg confidence: 0.88)
- Token cost: 220,789 input · 0 output

## Community Hubs (Navigation)
- Module Facades & CLI
- Climber Profile Model
- FastAPI Endpoints
- Coach Agent Tools
- Stats Query Builder
- PWA Plans & Profile UI
- Project Docs & Chat Streaming
- LLM Context Rendering
- sboulder WebSocket Sync
- LLM Client & Tool Loop
- ClimbingCoach Orchestrator
- BoulderDB Reads & Schema
- BoulderDB Writes
- PWA Manifest & Icons
- Boulder Model
- Comments & Date Parsing
- Server & Test Runtime
- Project Package

## God Nodes (most connected - your core abstractions)
1. `ClimbingCoach` - 37 edges
2. `ClimberProfile` - 29 edges
3. `CoachTools` - 28 edges
4. `StatsBuilder` - 22 edges
5. `LLMClient` - 20 edges
6. `FakeCoach` - 18 edges
7. `BoulderDB` - 17 edges
8. `SBoulderCollector` - 17 edges
9. `ClimbingStats` - 16 edges
10. `PromptBuilder` - 12 edges

## Surprising Connections (you probably didn't know these)
- `FakeCoach test double` --semantically_similar_to--> `ClimbingCoach`  [INFERRED] [semantically similar]
  AGENTS.md → climbing_coach/src/coach.py
- `AGENTS.md Layout` --references--> `ClimbingCoach`  [EXTRACTED]
  AGENTS.md → climbing_coach/src/coach.py
- `chat.html (PWA frontend)` --implements--> `Climbing-coach PWA (single-user)`  [INFERRED]
  climbing_coach/chat.html → AGENTS.md
- `saveProfile()` --conceptually_related_to--> `sboulder_user_id (authoritative profile link)`  [INFERRED]
  climbing_coach/chat.html → AGENTS.md
- `syncNow()` --conceptually_related_to--> `sboulder.com (Arkose+ gyms data source)`  [INFERRED]
  climbing_coach/chat.html → AGENTS.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Inline plan proposal lifecycle (poll, propose, edit, accept/reject)** — climbing_coach_chat_checkfornewplans, climbing_coach_chat_addplanproposal, climbing_coach_chat_renderproposalview, climbing_coach_chat_showplaneditform, climbing_coach_chat_saveplanedits, climbing_coach_chat_rejectplanproposal [EXTRACTED 1.00]
- **Streaming chat flow with stale-session guard and STREAM_ERROR handling** — climbing_coach_chat_startsession, climbing_coach_chat_sendmessage, climbing_coach_chat_streamintobubble, climbing_coach_chat_sessiontoken, agents_stream_error_marker [INFERRED 0.95]
- **Profile tab load/edit/save flow** — climbing_coach_chat_loadprofile, climbing_coach_chat_renderprofileform, climbing_coach_chat_rendergyms, climbing_coach_chat_renderinjuries, climbing_coach_chat_collectprofilefromform, climbing_coach_chat_saveprofile [EXTRACTED 1.00]

## Communities (25 total, 15 thin omitted)

### Community 0 - "Module Facades & CLI"
Cohesion: 0.07
Nodes (12): Injury, CoachMode, _setter(), PlanBlock, SessionPlan, _blocks(), encode_grade_level(), GradeInfo (+4 more)

### Community 1 - "Climber Profile Model"
Cohesion: 0.08
Nodes (14): ClimberProfile, clear_sessions(), client(), failing_stream(), FakeCoach, register_session(), test_chat_stream_crash_emits_error_marker(), test_delete_plan_not_found_returns_404() (+6 more)

### Community 2 - "FastAPI Endpoints"
Cohesion: 0.09
Nodes (22): chat(), chat_stream(), ChatRequest, delete_plan(), edit_plan(), get_available_gyms(), _get_last_sync(), get_plan() (+14 more)

### Community 4 - "Stats Query Builder"
Cohesion: 0.10
Nodes (4): RecentAscent, StatsBuilder, decode_grade(), _now_iso()

### Community 5 - "PWA Plans & Profile UI"
Cohesion: 0.08
Nodes (26): Agent memory files (coach_notes.json, coach_plans.json), addPlanProposal(), checkForNewPlans(), deletePlan(), editableItemHtml(), editSectionHtml(), gymChipHtml(), gymLabel() (+18 more)

### Community 6 - "Project Docs & Chat Streaming"
Cohesion: 0.10
Nodes (20): Climbing-coach PWA (single-user), database/climbing.db (SQLite), Gotchas, AGENTS.md Layout, Manual sync CLI (src.sboulder_collector), OpenRouter (OpenAI-compatible API), sboulder.com (Arkose+ gyms data source), sboulder_user_id (authoritative profile link) (+12 more)

### Community 7 - "LLM Context Rendering"
Cohesion: 0.11
Nodes (3): ClimbingStats, RouteTypeStat, PromptBuilder

### Community 13 - "PWA Manifest & Icons"
Cohesion: 0.20
Nodes (10): PWA App Icon 192px (black triangle on blue), Triangle/Peak Motif (climbing summit symbol), PWA App Icon 512px (black triangle/peak on blue), background_color, display, icons, name, short_name (+2 more)

### Community 14 - "Boulder Model"
Cohesion: 0.18
Nodes (3): Boulder, decode_route_types(), _now_iso()

### Community 20 - "Server & Test Runtime"
Cohesion: 0.50
Nodes (3): FakeCoach test double, Running the server, Running the tests

## Knowledge Gaps
- **6 isolated node(s):** `test-arkose`, `Running the server`, `Running the tests`, `Service worker registration (/sw.js)`, `Inline plan proposal (accept / edit / reject)` (+1 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 167 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **15 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ClimbingCoach` connect `ClimbingCoach Orchestrator` to `Module Facades & CLI`, `Climber Profile Model`, `FastAPI Endpoints`, `Coach Agent Tools`, `Stats Query Builder`, `Project Docs & Chat Streaming`, `LLM Context Rendering`, `sboulder WebSocket Sync`, `LLM Client & Tool Loop`, `Stats Sync & Profile Save`, `Agent Chat Turns`, `Session Setup & History`, `Plan Extraction`, `Server & Test Runtime`?**
  _High betweenness centrality (0.228) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `ClimbingCoach` (e.g. with `FakeCoach test double` and `ClimberProfile`) actually correct?**
  _`ClimbingCoach` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `test-arkose`, `Running the server`, `Running the tests` to the rest of the system?**
  _6 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Module Facades & CLI` be split into smaller, more focused modules?**
  _Cohesion score 0.06641604010025062 - nodes in this community are weakly interconnected._
- **Why does `ClimberProfile` connect `Climber Profile Model` to `Module Facades & CLI`, `FastAPI Endpoints`, `LLM Context Rendering`, `ClimbingCoach Orchestrator`?**
  _High betweenness centrality (0.141) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `ClimberProfile` (e.g. with `start_session()` and `update_profile()`) actually correct?**
  _`ClimberProfile` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `Climber Profile Model` be split into smaller, more focused modules?**
  _Cohesion score 0.07862679955703211 - nodes in this community are weakly interconnected._