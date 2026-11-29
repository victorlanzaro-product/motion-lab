# Roteiro de teste com câmera — Sprints 19 e 20

Este é o checkpoint humano das duas sprints, feito pelo Victor, sozinho, na
máquina local. Nada é gravado: nem vídeo, nem frames, nem rosto. Só valem as
anotações desta planilha.

## Preparação (5 min)

```bash
git switch sprint-20 && git pull
uv sync --all-extras
uv run python scripts/doctor.py          # deve terminar sem pendências
uv run python scripts/hello_web.py --actions --camera 1 --open
```

> Neste Mac, o índice 0 é a câmera do iPhone (Continuity), que entrega quadro
> preto quando o iPhone está bloqueado ou longe. A FaceTime HD é o índice `1`.
> Se a imagem ficar preta, troque o `--camera`.

- Use a luz normal do ambiente e fique a ~1,5–2 m da câmera.
- Abra **só uma aba**. A segunda aba só entra no teste B4.
- Anote a hora de início. Para medir o tempo, use o relógio do celular.

## Parte A — Calibração (S19)

| # | Tarefa | Como | Esperado | Resultado (✅/❌ + observação) |
|---|---|---|---|---|
| A1 | Sem ninguém | Saia do quadro | "Nenhuma pessoa detectada." Nunca "parado"/"idle" | |
| A2 | Braço cortado | Fique com um braço fora do quadro, pela borda | A mensagem cita a junta e a borda **do lado certo da tela** | |
| A3 | Longe demais | Afaste-se até ~3–4 m | "Aproxime-se da câmera." | |
| A4 | Perto demais | Chegue a ~0,5 m | "Afaste-se da câmera." | |
| A5 | Enquadrar sem ajuda | Siga só as instruções da tela, sem olhar este roteiro | A barra "mantenha a posição" enche e a etapa vira "Gesto". **Anote o tempo** | tempo: ___ s |
| A6 | Gesto | Levante um braço acima do ombro | A etapa vira "Concluído" | tempo: ___ s |
| A7 | Refazer | Clique em "Refazer calibração" | Volta para "Enquadramento" e pede para segurar a posição de novo | |
| A8 | Estados sem orientação | Durante A1–A7, houve momento sem instrução útil? | Anote qual | |

**Meta exploratória:** enquadramento + gesto em até 2 min sem ajuda. É hipótese,
não critério de aprovação.

**Limites de distância:** anote a distância aproximada em que aparece "Aproxime-se"
e a distância em que aparece "Afaste-se". Esses números servem para ajustar
`shoulder_width_min/max` (hoje 0,12–0,45, sem calibração).

## Parte B — Ações por gesto (S20)

Antes de começar, confira que o painel "Ações" aparece; ele só aparece com `--actions`.

| # | Tarefa | Como | Esperado | Resultado |
|---|---|---|---|---|
| B1 | Nada dispara desarmado | Sem armar, faça os 3 gestos | Nenhuma ação acontece | |
| B2 | Armar | Clique em "Armar" | Aparece "AÇÕES ARMADAS"; ~1 s de aquecimento | |
| B3 | Cada ação, 5× | `arm_raised` → marcador; `arms_crossed` → congela/descongela a imagem; `arms_open` → abre/fecha a calibração | Conta regressiva de 0,8 s e depois a ação. **Conte os acertos** | mark __/5 · freeze __/5 · panel __/5 |
| B4 | Outra aba | Abra uma 2ª aba | A 2ª aba mostra "AÇÕES ARMADAS em outra aba" e não executa nada | |
| B5 | Cancelar | Faça um gesto e aperte Esc ou Cancelar durante a contagem | Nada é executado | __/3 cancelados |
| B6 | Sair do quadro | Faça um gesto e saia do quadro durante a contagem | É cancelado | |
| B7 | Desarmar | Clique em "Desarmar" | O aviso some; gestos não disparam mais | |

### Controles negativos (o mais importante): **falsos disparos**

Com as ações **armadas**, faça cada movimento por ~30 s, de forma natural, **sem
querer** acionar nada. Anote toda ação executada.

| # | Movimento | Ações executadas sem querer |
|---|---|---|
| N1 | Coçar a cabeça / arrumar o cabelo | |
| N2 | Espreguiçar | |
| N3 | Cruzar os braços como quem espera | |
| N4 | Gesticular falando ao telefone | |
| N5 | Pegar algo na mesa e voltar | |
| N6 | Acenar (`wave` não está mapeado) | |

## Depois do teste

1. Cole esta planilha preenchida aqui no chat, ou salve como
   `docs/sprints/19-20-resultado-camera.md`.
2. O maestro analisa os resultados e propõe:
   - ajuste dos limites de distância (S19);
   - para cada falso disparo, a causa e a correção;
   - a recomendação sobre ligar ou não as ações por padrão.
3. **Regra:** `actions_enabled` só passa a ligado por padrão se N1–N6 tiverem
   zero disparos ou se os falsos disparos estiverem entendidos e corrigidos.
