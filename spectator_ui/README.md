# Spectator UI

Flutter spectator console for Captain Sonar multi-agent matches.

## Features

- Red team cards pinned on top, blue team cards pinned on bottom.
- Four role cards per team: captain, first mate, engineer, radio operator.
- Live polling from backend snapshot endpoints.
- Communication feed showing role-to-role messages by turn.
- Captain route drawing from trail cells.
- First mate charge tracks with segmented system fill.
- Engineer node matrix with crossed marks for breakdowns and cleanup resets.
- Radio operator enemy hypothesis map with inferred enemy trace over time.
- Command board panel showing active team, forced turns, winner, and cleanup events.

## Run

```bash
cd /Users/denyssenkin/PycharmProjects/sonar_llm/spectator_ui
/Users/denyssenkin/Downloads/flutter/bin/flutter pub get
/Users/denyssenkin/Downloads/flutter/bin/flutter run -d chrome --dart-define=API_BASE_URL=http://127.0.0.1:8787
```

If your backend is remote, keep an SSH tunnel open:

```bash
ssh -N -L 8787:127.0.0.1:8787 <user>@<remote-host>
```
