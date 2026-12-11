# local_genAIagentic_swarm

Uno sciame di modelli linguistici **locali** (via [Ollama](https://ollama.com)) che conversano tra
loro e, con il workspace attivo, **costruiscono insieme cartelle e file di testo** in una cartella
isolata. Si segue tutto in tempo reale da una pagina web.

Usa solo la libreria standard di Python (3.12+): non c'è niente da installare oltre a Ollama.

## Avvio

Con Ollama in esecuzione e almeno due modelli scaricati (es. `ollama pull qwen3:4b`,
`ollama pull gemma3:4b`):

```powershell
python -m ollama_dialogue --open
```

Si apre <http://127.0.0.1:8765>. Opzioni: `--port`, `--ollama http://host:11434`,
`--runs <cartella dei log>`.

## Cosa si può fare

- Da 2 a 6 agenti, ciascuno con nome, modello, temperatura e ruolo (system prompt).
- Scenari pronti: dibattito, maestro socratico, brainstorming, conversazione libera (con un
  ruolo diverso per ogni agente) e **vibe coding**.
- Turni a rotazione o casuali, numero di turni, token per turno, contesto (`num_ctx`), budget di
  token per i modelli che ragionano, parola di chiusura facoltativa.
- Pausa, ripresa e stop; si interviene come **Moderatore** in qualunque momento.
- Esportazione in Markdown e log completo in JSONL (configurazione, messaggi, ragionamento,
  chiamate agli strumenti, token, tempi) in `ollama_dialogue/runs/`.

## Workspace condiviso (swarm agentico)

Con l'opzione "Workspace condiviso", gli agenti il cui modello ha la capacità `tools` di Ollama
lavorano in una cartella dedicata con il tool calling nativo:

| Strumento | Cosa fa |
|---|---|
| `list_files` | elenca file e cartelle |
| `read_file` | legge un file di testo |
| `write_file` | crea o sovrascrive un file (contenuto completo) |
| `make_dir` | crea una cartella |

In ogni turno un agente può fare fino a 6 giri di strumenti, poi risponde a parole dicendo cosa
ha fatto. Tutti vedono l'albero dei file e un estratto dei file modificati di recente; le azioni
di ciascuno entrano nella cronologia ("azioni sul workspace: scritto src/gioco.py"). I modelli
senza strumenti (es. `gemma3:4b`) vedono il workspace e partecipano a parole, per esempio come
revisori. Un pannello a destra mostra i file e il loro contenuto mentre vengono scritti.

**Limiti di sicurezza** ([workspace.py](ollama_dialogue/workspace.py)): solo percorsi relativi,
controllati dopo la risoluzione (niente `..`, unità disco, flussi `:`, nomi nascosti o riservati
di Windows); solo estensioni di testo; massimo 100 KB per file e 200 file; nulla viene
cancellato o eseguito. Ogni conversazione ha la sua cartella in `ollama_dialogue/workspaces/`,
oppure una con nome fisso per continuare un progetto tra più conversazioni.

## Come funziona

- **Prospettiva** ([dialogue.py](ollama_dialogue/dialogue.py), `perspective`): ogni modello vede i
  propri messaggi come `assistant` e quelli degli altri come `user`, preceduti da `[Nome]:`; i
  messaggi `user` consecutivi vengono uniti.
- **Nessuno parla per gli altri**: la generazione si ferma (sequenze di `stop` di Ollama) quando
  un modello inizia una battuta `[Nome]:` di un altro; se una variante sfugge, la risposta viene
  tagliata e il log conserva il testo originale. Vengono tolte anche le etichette e le parentesi
  quadre che i modelli piccoli copiano dalla cronologia.
- **Modelli che ragionano** (es. `qwen3:4b`, che ragiona sempre): ricevono sempre `think: true`,
  così il ragionamento arriva separato, compare in un riquadro richiudibile e non passa agli
  altri; ha un budget di token proprio (4096 di default).
- **Server** ([server.py](ollama_dialogue/server.py)): una conversazione alla volta in un thread,
  token inviati alla pagina man mano (Server-Sent Events su `/api/events`).

## Cosa abbiamo osservato con modelli da 3-4B

Prove su una RTX 3060 Laptop (6 GB) con `qwen3:4b`, `gemma3:4b`, `phi4-mini` e `llama3.2:3b`:

- Senza `num_ctx` Ollama può caricare un modello con il contesto massimo (262k per qwen3: 43 GB,
  quasi tutto su CPU): lo strumento lo imposta sempre (8192 di default).
- `phi4-mini` ha scritto le battute degli altri agenti, e `llama3.2` ha poi "dato ragione" a una
  frase che Gemma non aveva mai detto: da qui le sequenze di stop.
- Senza ruoli i modelli piccoli o assecondano (gemma3) o tirano dritto per la loro strada
  (qwen3); con ruoli distinti la discussione migliora molto.
- Un fatto inventato da un agente può diventare la base comune del gruppo: le sequenze di stop
  impediscono di attribuire frasi ad altri, non di affermare il falso a proprio nome.

## Test

```powershell
python -m pytest
```

I test non richiedono Ollama: usano un client finto, anche per un turno agentico completo.

## Licenza

MIT, vedi [LICENSE](LICENSE).
