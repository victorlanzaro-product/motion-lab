# Sprint 20 — Ações locais por gesto (desligadas por padrão)

Roadmap: proposta S20 do `docs/ROADMAP-v3.md`. Integração na branch `sprint-20`,
criada a partir de `sprint-19` (PR #21 ainda sem merge; o PR da S20 fica empilhado).
Contrato: `docs/sprints/20-actions.contract.json`. Os testes dos dois lados leem
esse arquivo, e só o maestro altera o contrato.

## Limite honesto

O roadmap condiciona liberar ações a entender os falsos disparos com câmera real
(checkpoints S14/S16). Por isso a feature sai **desligada**
(`WebConfig.actions_enabled = False`). Os testes sintéticos provam a lógica de
segurança, mas não provam o reconhecimento. Para ligar, é preciso o checkpoint
do Victor.

## Objetivo

Ligar os gestos estáveis já emitidos pelo `GestureEngine` (eventos de borda) a 3
ações **de interface, reversíveis, dentro do próprio app**:

| gesto | ação | efeito no navegador (reversível) |
|---|---|---|
| `arm_raised` | `mark` | adiciona um marcador com o timestamp na lista "Marcadores" |
| `arms_crossed` | `toggle_freeze` | congela ou descongela a imagem e os desenhos (o pipeline continua rodando) |
| `arms_open` | `toggle_panel` | abre ou fecha o painel de calibração |

Fica de fora: atalhos globais do SO, OSC, rede, gravação de dataset e qualquer
outra ação irreversível. `wave` não está no mapeamento.

## Regras (servidor decide, navegador executa)

`backend/actions/engine.py` é Python puro (sem câmera e sem web), com relógio =
timestamp do frame.

**Modos:** `disarmed` → `warming` → `armed` → `pending` → `cooldown` → `armed`.

1. **Armar** só por comando explícito do usuário (`action_arm`, via botão),
   **nunca por gesto**. `arm(now)` leva `disarmed` para `warming` e define
   `warming_until = now + warmup_seconds` e
   `expires_at = now + armed_timeout_seconds`. Armar quando já está armado só
   renova `expires_at`.
2. `update(timestamp, gestures, guidance_state, stream) -> list[outcome]` roda
   uma vez por frame. A ordem é esta:
   1. **Gap.** Se `timestamp - last > max_gap`: um `pending` é cancelado com
      reason `gap`. Se o modo for `warming`, `armed`, `pending` ou `cooldown`,
      volta para `warming` com novo `warming_until` (revisado: `warming` incluído
      para que um arme com timestamp velho nunca pule o aquecimento).
   2. **Expiração.** Se `timestamp >= expires_at`: um `pending` é cancelado com
      reason `timeout` e o motor desarma com `last_reason="timeout"`.
   3. **Transições de tempo.** `warming` vira `armed` quando
      `timestamp >= warming_until`. `cooldown` vira `armed` quando
      `timestamp >= cooldown_until`.
   4. **Pendente.** Se `guidance_state != "ready"`, cancela com reason
      `not_ready`. Senão, se `stream == "degraded"`, cancela com reason
      `degraded`. Senão, se `timestamp >= commit_at`, faz o **commit**: gera
      exatamente um outcome `committed`, muda para `cooldown` com
      `cooldown_until = timestamp + cooldown_seconds` e renova `expires_at`.
   5. **Gestos do frame**, na ordem recebida:
      - Em `armed` e sem pendente nesse frame: o primeiro gesto mapeado com
        `guidance_state == "ready"` e `stream == "ok"` vira `pending` com
        `commit_at = timestamp + pending_seconds`.
      - Gesto não mapeado gera `ignored/unmapped`.
      - Gesto mapeado sem `ready` gera `ignored/not_ready`.
      - Gesto mapeado com stream degradado gera `ignored/degraded`.
      - Qualquer gesto em outro modo gera `ignored/<modo>`. Isso inclui um
        segundo gesto no mesmo frame, que gera `ignored/pending`.
3. `cancel(now)` com `pending` gera `cancelled/user` e volta para `armed`. Sem
   pendente, não faz nada.
4. `disarm(now, reason)` cancela o `pending` com reason `disarm` (ou a reason
   dada) e muda para `disarmed`, com `last_reason=reason`.
5. `guidance_state=None` (sem guidance) conta como não `ready`.
6. Os timestamps são arredondados com 3 casas no wire.

**Integração web** (`backend/web/`):

- `WebConfig.actions_enabled=False` e `WebConfig.actions: ActionConfig`.
- `hello.actions` segue os exemplos `hello_actions_*` do contrato. Com a feature
  desligada, `mapping` vai vazio.
- **Um dono só.** A aba que armou é a dona, no mesmo padrão de lock do recorder
  (S12).
  - `action_arm` de outra aba enquanto houver dono recebe um `action_status`
    com `error="busy"` só para quem pediu.
  - `action_disarm` e `action_cancel` só valem para o dono.
  - Se o dono desconectar, o motor desarma com `owner_left`.
  - Se a câmera entrar em `recovering`, o motor desarma com `reconnect`.
  - Revisado: a câmera em `failed` também desarma com `reconnect`. `action_arm`
    só é aceito com o pipeline `live` e com um frame desta sessão (senão vem
    `error="no_frame"`). O timestamp do último frame zera ao iniciar, encerrar ou
    entrar em `recovering`.
  - Códigos de erro (`contract.errors`): `disabled`, `busy`, `no_frame`,
    `not_owner` e `nothing_pending` (este quando um cancel não encontra pendente).
- **Feature desligada:** qualquer comando `action_*` recebe
  `status_disabled_refusal`, e o motor nunca roda.
- **Envio de `action_status`.** Vai para todos os assinantes, com `owner`
  calculado por assinante, sempre que `mode`, `pending` ou `last_reason`
  mudarem. Não vai a cada frame.
- **Envio de `action_event`.** Vai **só para o dono**, e só nos outcomes
  `committed` e `cancelled`. Os `ignored` não vão para o wire (ficam na
  avaliação offline).
- O motor recebe os gestos, o `guidance.state` e o `guidance.stream` do **mesmo
  frame**, já calculados no pipeline.

**Navegador** (`frontend/actions.js`, puro):

- Executa o efeito só para `action_event.outcome == "committed"` recebido. Ações
  fora da allowlist são ignoradas.
- Botões: Armar, Desarmar e Cancelar (este só aparece com `pending`). `Esc`
  cancela o pendente; sem pendente, desarma.
- Indicador "AÇÕES ARMADAS" visível em **todas** as abas quando o modo não é
  `disarmed`, no mesmo espírito do "GRAVANDO" do S12. Nas abas que não são donas,
  o texto indica que outra aba armou. O efeito só roda se a aba for a dona
  (defesa em profundidade, além do filtro do servidor).
- Contagem regressiva do pendente usando `commit_at` e o timestamp do último
  frame. Sem relógio de parede.
- Nenhum texto fala em confiança ou porcentagem.

## Workers

| # | Agente | Branch | Fase | Escopo |
|---|---|---|---|---|
| W1 | Codex | `sprint-20-engine` | 1 | `backend/actions/__init__.py`, `backend/actions/engine.py`, `tests/test_action_engine.py` |
| W2 | Codex | `sprint-20-web` | 2 (após W1) | `backend/web/{app,payload,pipeline}.py`, `tests/test_web_actions.py`, `tests/test_web.py` |
| W3 | Cursor | `sprint-20-frontend` | 1 | `frontend/actions.js`, `frontend/actions.test.js`, `frontend/{app.js,index.html,style.css}` |
| W4 | Claude | `sprint-20-scenarios` | 2 (após W1) | `tests/fixtures/actions/scenarios.json`, `tests/test_action_scenarios.py`, `scripts/simulate_actions.py` |
| W5 | Cursor | `sprint-20-demo` | 1 | `demos/museum-installation/**` (cena sintética de ações) |

## Aceite (gates)

- `uv run pytest -q` e `node --test frontend/` passam, e também
  `node --test demos/museum-installation/tests/`.
- Diff de cada worker dentro do escopo.
- `scripts/simulate_actions.py` roda o catálogo de cenários e imprime uma tabela:
  cenário, esperado, obtido, falsos disparos. **Zero** commits inesperados.
- README: linha S20 + "Decisões do Sprint 20" (maestro).
- **Checkpoint humano (Victor, câmera):** sessão roteirizada com gestos
  intencionais e controles negativos (coçar a cabeça, cruzar os braços sem
  querer, sair do quadro). Medir commits corretos, falsos disparos e
  cancelamentos. Só considerar ligar `actions_enabled` se os falsos disparos
  estiverem entendidos.
