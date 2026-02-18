import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../data/spectator_api.dart';
import '../data/spectator_models.dart';

class _EngineerCardNodeSpec {
  const _EngineerCardNodeSpec({
    required this.track,
    required this.x,
    required this.y,
  });

  final String track;
  final double x;
  final double y;
}

class _ExpandedCardSelection {
  const _ExpandedCardSelection({required this.teamId, required this.role});

  final String teamId;
  final String role;
}

const Map<String, int> _systemThresholds = <String, int>{
  'torpedo': 3,
  'sonar': 2,
  'drone': 3,
  'mine': 2,
  'silence': 5,
};

const List<String> _systemsOrder = <String>[
  'torpedo',
  'sonar',
  'drone',
  'mine',
  'silence',
];

const List<String> _rolesOrder = <String>[
  'radio_operator',
  'captain',
  'first_mate',
  'engineer',
];

const List<String> _experimentModes = <String>[
  'no_rl',
  'train_rl',
  'run_trained',
];

const List<String> _runProfiles = <String>[
  'mirror_self_play',
  'trained_vs_no_rl',
];

const List<String> _engineerDirections = <String>['W', 'N', 'S', 'E'];

const Map<String, _EngineerCardNodeSpec>
_engineerCardNodes = <String, _EngineerCardNodeSpec>{
  'W.top_torpedo': _EngineerCardNodeSpec(track: 'torpedo', x: 0.18, y: 0.42),
  'W.top_mine': _EngineerCardNodeSpec(track: 'mine', x: 0.60, y: 0.42),
  'W.top_sonar': _EngineerCardNodeSpec(track: 'sonar', x: 0.60, y: 0.70),
  'W.lower_radiation_left': _EngineerCardNodeSpec(
    track: 'radiation',
    x: 0.22,
    y: 0.90,
  ),
  'W.lower_radiation_right': _EngineerCardNodeSpec(
    track: 'radiation',
    x: 0.46,
    y: 0.90,
  ),
  'N.top_mine': _EngineerCardNodeSpec(track: 'mine', x: 0.14, y: 0.23),
  'N.top_torpedo': _EngineerCardNodeSpec(track: 'torpedo', x: 0.14, y: 0.55),
  'N.top_sonar': _EngineerCardNodeSpec(track: 'sonar', x: 0.62, y: 0.55),
  'N.lower_mine': _EngineerCardNodeSpec(track: 'mine', x: 0.28, y: 0.90),
  'N.lower_radiation': _EngineerCardNodeSpec(
    track: 'radiation',
    x: 0.78,
    y: 0.90,
  ),
  'S.top_sonar': _EngineerCardNodeSpec(track: 'sonar', x: 0.23, y: 0.23),
  'S.top_mine': _EngineerCardNodeSpec(track: 'mine', x: 0.23, y: 0.54),
  'S.top_torpedo': _EngineerCardNodeSpec(track: 'torpedo', x: 0.50, y: 0.54),
  'S.lower_torpedo': _EngineerCardNodeSpec(track: 'torpedo', x: 0.35, y: 0.90),
  'S.lower_radiation': _EngineerCardNodeSpec(
    track: 'radiation',
    x: 0.72,
    y: 0.90,
  ),
  'E.top_sonar': _EngineerCardNodeSpec(track: 'sonar', x: 0.22, y: 0.23),
  'E.top_silence': _EngineerCardNodeSpec(track: 'silence', x: 0.58, y: 0.54),
  'E.top_torpedo': _EngineerCardNodeSpec(track: 'torpedo', x: 0.88, y: 0.54),
  'E.lower_radiation': _EngineerCardNodeSpec(
    track: 'radiation',
    x: 0.22,
    y: 0.90,
  ),
  'E.lower_sonar': _EngineerCardNodeSpec(track: 'sonar', x: 0.54, y: 0.90),
};

const Map<String, Color> _teamColors = <String, Color>{
  'red': Color(0xFFFF5966),
  'blue': Color(0xFF4AC9FF),
};

const Map<String, Color> _roleColors = <String, Color>{
  'captain': Color(0xFF66E7FF),
  'first_mate': Color(0xFFFFCF6D),
  'engineer': Color(0xFF8FFF9E),
  'radio_operator': Color(0xFFFF8DD4),
};

class SpectatorScreen extends StatefulWidget {
  const SpectatorScreen({super.key, required this.apiBaseUrl});

  final String apiBaseUrl;

  @override
  State<SpectatorScreen> createState() => _SpectatorScreenState();
}

class _SpectatorScreenState extends State<SpectatorScreen> {
  late final SpectatorApi _api = SpectatorApi(baseUrl: widget.apiBaseUrl);
  final FocusNode _overlayFocusNode = FocusNode(debugLabel: 'cardOverlay');
  final Map<String, List<_GridPoint>> _radioTraces =
      <String, List<_GridPoint>>{};
  final Map<String, _GridPoint> _radioBestHypothesis = <String, _GridPoint>{};
  Timer? _pollTimer;

  SpectatorSnapshot? _snapshot;
  _ExpandedCardSelection? _expandedCard;
  String? _error;
  bool _loading = true;
  bool _refreshInFlight = false;
  bool _actionInFlight = false;
  DateTime? _lastPullAt;
  String _selectedMode = 'no_rl';
  String _selectedRunProfile = 'mirror_self_play';
  bool _modeInitialized = false;

  @override
  void initState() {
    super.initState();
    _refresh();
    _pollTimer = Timer.periodic(const Duration(milliseconds: 850), (_) {
      _refresh(silentOnError: true);
    });
  }

  @override
  void dispose() {
    _pollTimer?.cancel();
    _overlayFocusNode.dispose();
    _api.dispose();
    super.dispose();
  }

  void _openExpandedCard(_ExpandedCardSelection selection) {
    setState(() {
      _expandedCard = selection;
    });
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _overlayFocusNode.requestFocus();
      }
    });
  }

  void _closeExpandedCard() {
    if (_expandedCard == null) {
      return;
    }
    setState(() {
      _expandedCard = null;
    });
  }

  Future<void> _refresh({bool silentOnError = false}) async {
    if (_refreshInFlight) {
      return;
    }
    _refreshInFlight = true;
    try {
      final SpectatorSnapshot snapshot = await _api.fetchSnapshot();
      if (!mounted) {
        return;
      }
      setState(() {
        _snapshot = snapshot;
        _loading = false;
        _error = null;
        _lastPullAt = DateTime.now();
        if (!_modeInitialized) {
          _selectedMode = snapshot.mode;
          _selectedRunProfile = snapshot.runProfile;
          _modeInitialized = true;
        } else if (_selectedMode.isEmpty) {
          _selectedMode = snapshot.mode;
        }
        if (_selectedRunProfile.isEmpty) {
          _selectedRunProfile = snapshot.runProfile;
        }
        _updateRadioTraces(snapshot);
      });
    } catch (err) {
      if (!mounted) {
        return;
      }
      setState(() {
        _loading = false;
        if (!silentOnError || _snapshot == null) {
          _error = err.toString();
        }
      });
    } finally {
      _refreshInFlight = false;
    }
  }

  void _updateRadioTraces(SpectatorSnapshot snapshot) {
    for (final String teamId in _teamColors.keys) {
      final RoleCardSnapshot? radioCard =
          snapshot.cards[teamId]?['radio_operator'];
      if (radioCard == null) {
        continue;
      }
      final JsonMap teamState = _map(radioCard.visibleState['team']);
      final List<_GridPoint> hypotheses = _pointsFromDynamic(
        teamState['enemy_hypotheses'],
      );
      if (hypotheses.isEmpty) {
        continue;
      }
      final String enemyTeamId = _opponentTeamId(teamId);
      final List<String> enemyDirections = _enemyMoveDirectionsSinceSurface(
        history: snapshot.history,
        enemyTeamId: enemyTeamId,
      );
      final _GridPoint anchor = _bestHypothesisForDirections(
        hypotheses: hypotheses,
        enemyDirections: enemyDirections,
        preferred: _radioBestHypothesis[teamId],
      );
      _radioBestHypothesis[teamId] = anchor;
      _radioTraces[teamId] = _traceFromEnemyDirections(
        anchor: anchor,
        enemyDirections: enemyDirections,
        maxPoints: 28,
      );
    }
  }

  Future<void> _executeControl(Future<ControlResult> Function() action) async {
    if (_actionInFlight) {
      return;
    }
    setState(() {
      _actionInFlight = true;
    });
    try {
      final ControlResult result = await action();
      if (!mounted) {
        return;
      }
      final String message;
      if (result.started) {
        message =
            'Started ${_modeLabel(result.mode)} (${result.jobType})'
            ' (match ${result.matchId ?? '-'})';
      } else if (result.stopRequested) {
        message = 'Stop requested';
      } else {
        message = result.reason.isEmpty ? 'Request completed' : result.reason;
      }
      _selectedMode = result.mode;
      _selectedRunProfile = result.runProfile;
      ScaffoldMessenger.of(
        context,
      ).showSnackBar(SnackBar(content: Text(message)));
      await _refresh();
    } catch (err) {
      if (!mounted) {
        return;
      }
      ScaffoldMessenger.of(
        context,
      ).showSnackBar(SnackBar(content: Text('Request failed: $err')));
    } finally {
      if (mounted) {
        setState(() {
          _actionInFlight = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final SpectatorSnapshot? snapshot = _snapshot;
    final _ExpandedCardSelection? expandedCard = _expandedCard;
    return Scaffold(
      body: Stack(
        children: <Widget>[
          const _Backdrop(),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.fromLTRB(14, 14, 14, 10),
              child: _loading && snapshot == null
                  ? const Center(child: CircularProgressIndicator())
                  : _buildDashboard(context, snapshot),
            ),
          ),
          if (expandedCard != null)
            Positioned.fill(
              child: KeyboardListener(
                focusNode: _overlayFocusNode,
                autofocus: true,
                onKeyEvent: (KeyEvent event) {
                  if (event is KeyDownEvent &&
                      event.logicalKey == LogicalKeyboardKey.escape) {
                    _closeExpandedCard();
                  }
                },
                child: _ExpandedRoleCardOverlay(
                  selection: expandedCard,
                  roleCard:
                      snapshot?.cards[expandedCard.teamId]?[expandedCard.role],
                  activeTeam:
                      (snapshot?.activeTeamId ?? expandedCard.teamId) ==
                      expandedCard.teamId,
                  radioTrace: expandedCard.role == 'radio_operator'
                      ? (_radioTraces[expandedCard.teamId] ??
                            const <_GridPoint>[])
                      : const <_GridPoint>[],
                  onClose: _closeExpandedCard,
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildDashboard(BuildContext context, SpectatorSnapshot? snapshot) {
    final bool online = _error == null && snapshot != null;
    final List<CommunicationLine> lines =
        snapshot?.communicationLines() ?? <CommunicationLine>[];
    final bool trainingMode = (snapshot?.jobType ?? 'none') == 'training';
    final bool wide = MediaQuery.sizeOf(context).width >= 1180;
    final Widget decks = wide
        ? _WideLayout(
            snapshot: snapshot,
            lines: lines,
            radioTraces: _radioTraces,
            onCardTap: _openExpandedCard,
          )
        : _CompactLayout(
            snapshot: snapshot,
            lines: lines,
            radioTraces: _radioTraces,
            onCardTap: _openExpandedCard,
          );

    Widget buildTopChrome() {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _HeaderBar(
            online: online,
            apiBaseUrl: widget.apiBaseUrl,
            status: snapshot?.status ?? 'idle',
            turnIndex: snapshot?.turnIndex ?? 0,
            matchId: snapshot?.matchId,
            activeTeam: snapshot?.activeTeamId ?? 'blue',
            winner: snapshot?.winner,
            lastPullAt: _lastPullAt,
            mode: snapshot?.mode ?? _selectedMode,
            runProfile: snapshot?.runProfile ?? _selectedRunProfile,
            jobType: snapshot?.jobType ?? 'none',
          ),
          const SizedBox(height: 10),
          _ControlRow(
            actionInFlight: _actionInFlight,
            selectedMode: _selectedMode,
            selectedRunProfile: _selectedRunProfile,
            runProfileEnabled: _selectedMode == 'run_trained',
            onModeChanged: (String value) {
              setState(() {
                _selectedMode = value;
              });
            },
            onRunProfileChanged: (String value) {
              setState(() {
                _selectedRunProfile = value;
              });
            },
            onStart: () => _executeControl(
              () => _api.startExperiment(
                mode: _selectedMode,
                runProfile: _selectedRunProfile,
              ),
            ),
            onStop: () => _executeControl(_api.stopExperiment),
            onRestart: () => _executeControl(
              () => _api.restartExperiment(
                mode: _selectedMode,
                runProfile: _selectedRunProfile,
              ),
            ),
            onRefresh: _refresh,
          ),
          if (_error != null) ...<Widget>[
            const SizedBox(height: 8),
            _ErrorBanner(message: _error!),
          ],
          if (trainingMode) ...<Widget>[
            const SizedBox(height: 8),
            _TrainingProgressPanel(snapshot: snapshot ?? _emptySnapshot()),
          ],
        ],
      );
    }

    if (!trainingMode || !wide) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          buildTopChrome(),
          const SizedBox(height: 10),
          Expanded(child: decks),
        ],
      );
    }

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double baselineTopHeight = _error == null ? 170 : 220;
        final double deckHeight = math.max(
          660,
          constraints.maxHeight - baselineTopHeight,
        );
        return SingleChildScrollView(
          physics: const ClampingScrollPhysics(),
          child: ConstrainedBox(
            constraints: BoxConstraints(minHeight: constraints.maxHeight),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                buildTopChrome(),
                const SizedBox(height: 10),
                SizedBox(height: deckHeight, child: decks),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _WideLayout extends StatelessWidget {
  const _WideLayout({
    required this.snapshot,
    required this.lines,
    required this.radioTraces,
    required this.onCardTap,
  });

  final SpectatorSnapshot? snapshot;
  final List<CommunicationLine> lines;
  final Map<String, List<_GridPoint>> radioTraces;
  final ValueChanged<_ExpandedCardSelection> onCardTap;

  @override
  Widget build(BuildContext context) {
    final SpectatorSnapshot safeSnapshot = snapshot ?? _emptySnapshot();
    return Column(
      children: <Widget>[
        Expanded(
          flex: 4,
          child: _TeamDeck(
            teamId: 'red',
            teamBoatName: _teamBoatName(safeSnapshot, 'red'),
            cardsByRole:
                safeSnapshot.cards['red'] ?? const <String, RoleCardSnapshot>{},
            activeTeamId: safeSnapshot.activeTeamId,
            radioTrace: radioTraces['red'] ?? const <_GridPoint>[],
            isTopDeck: true,
            onCardTap: onCardTap,
          ),
        ),
        const SizedBox(height: 10),
        Expanded(
          flex: 2,
          child: Row(
            children: <Widget>[
              Expanded(
                flex: 3,
                child: _CommunicationPanel(
                  lines: lines,
                  lastTurn: safeSnapshot.lastTurn,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(flex: 2, child: _StateBoard(snapshot: safeSnapshot)),
            ],
          ),
        ),
        const SizedBox(height: 10),
        Expanded(
          flex: 4,
          child: _TeamDeck(
            teamId: 'blue',
            teamBoatName: _teamBoatName(safeSnapshot, 'blue'),
            cardsByRole:
                safeSnapshot.cards['blue'] ??
                const <String, RoleCardSnapshot>{},
            activeTeamId: safeSnapshot.activeTeamId,
            radioTrace: radioTraces['blue'] ?? const <_GridPoint>[],
            isTopDeck: false,
            onCardTap: onCardTap,
          ),
        ),
      ],
    );
  }
}

class _CompactLayout extends StatelessWidget {
  const _CompactLayout({
    required this.snapshot,
    required this.lines,
    required this.radioTraces,
    required this.onCardTap,
  });

  final SpectatorSnapshot? snapshot;
  final List<CommunicationLine> lines;
  final Map<String, List<_GridPoint>> radioTraces;
  final ValueChanged<_ExpandedCardSelection> onCardTap;

  @override
  Widget build(BuildContext context) {
    final SpectatorSnapshot safeSnapshot = snapshot ?? _emptySnapshot();
    return ListView(
      children: <Widget>[
        _TeamDeck(
          teamId: 'red',
          teamBoatName: _teamBoatName(safeSnapshot, 'red'),
          cardsByRole:
              safeSnapshot.cards['red'] ?? const <String, RoleCardSnapshot>{},
          activeTeamId: safeSnapshot.activeTeamId,
          radioTrace: radioTraces['red'] ?? const <_GridPoint>[],
          isTopDeck: true,
          onCardTap: onCardTap,
        ),
        const SizedBox(height: 10),
        SizedBox(height: 300, child: _StateBoard(snapshot: safeSnapshot)),
        const SizedBox(height: 10),
        SizedBox(
          height: 300,
          child: _CommunicationPanel(
            lines: lines,
            lastTurn: safeSnapshot.lastTurn,
          ),
        ),
        const SizedBox(height: 10),
        _TeamDeck(
          teamId: 'blue',
          teamBoatName: _teamBoatName(safeSnapshot, 'blue'),
          cardsByRole:
              safeSnapshot.cards['blue'] ?? const <String, RoleCardSnapshot>{},
          activeTeamId: safeSnapshot.activeTeamId,
          radioTrace: radioTraces['blue'] ?? const <_GridPoint>[],
          isTopDeck: false,
          onCardTap: onCardTap,
        ),
      ],
    );
  }
}

class _TeamDeck extends StatelessWidget {
  const _TeamDeck({
    required this.teamId,
    required this.teamBoatName,
    required this.cardsByRole,
    required this.activeTeamId,
    required this.radioTrace,
    required this.isTopDeck,
    required this.onCardTap,
  });

  final String teamId;
  final String teamBoatName;
  final Map<String, RoleCardSnapshot> cardsByRole;
  final String activeTeamId;
  final List<_GridPoint> radioTrace;
  final bool isTopDeck;
  final ValueChanged<_ExpandedCardSelection> onCardTap;

  @override
  Widget build(BuildContext context) {
    final bool activeTeam = teamId == activeTeamId;
    final Color teamColor = _teamColors[teamId] ?? Colors.white;
    return Container(
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: teamColor.withValues(alpha: 0.5), width: 1.3),
        gradient: LinearGradient(
          begin: isTopDeck ? Alignment.topLeft : Alignment.bottomLeft,
          end: isTopDeck ? Alignment.bottomRight : Alignment.topRight,
          colors: <Color>[
            teamColor.withValues(alpha: 0.18),
            const Color(0xFF10182A).withValues(alpha: 0.92),
          ],
        ),
      ),
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Column(
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  activeTeam ? Icons.play_arrow_rounded : Icons.circle,
                  color: activeTeam ? teamColor : Colors.white54,
                  size: activeTeam ? 20 : 11,
                ),
                const SizedBox(width: 6),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Text(
                        teamId.toUpperCase(),
                        style: Theme.of(context).textTheme.titleLarge?.copyWith(
                          color: teamColor,
                          letterSpacing: 1.6,
                        ),
                      ),
                      if (teamBoatName.isNotEmpty)
                        Text(
                          teamBoatName,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: Theme.of(context).textTheme.bodySmall
                              ?.copyWith(
                                color: Colors.white70,
                                letterSpacing: 0.6,
                              ),
                        ),
                    ],
                  ),
                ),
                Text(
                  activeTeam ? 'ACTIVE TURN' : 'STANDBY',
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: activeTeam ? teamColor : Colors.white70,
                    letterSpacing: 1.0,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Expanded(
              child: LayoutBuilder(
                builder: (BuildContext context, BoxConstraints constraints) {
                  final bool rowLayout = constraints.maxWidth > 1200;
                  if (rowLayout) {
                    return Row(
                      children: _rolesOrder
                          .map(
                            (String role) => Expanded(
                              child: Padding(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 4,
                                ),
                                child: _RoleCard(
                                  teamId: teamId,
                                  role: role,
                                  roleCard: cardsByRole[role],
                                  activeTeam: activeTeam,
                                  radioTrace: role == 'radio_operator'
                                      ? radioTrace
                                      : const <_GridPoint>[],
                                  onTap: () => onCardTap(
                                    _ExpandedCardSelection(
                                      teamId: teamId,
                                      role: role,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          )
                          .toList(growable: false),
                    );
                  }

                  return ListView(
                    scrollDirection: Axis.horizontal,
                    children: _rolesOrder
                        .map(
                          (String role) => SizedBox(
                            width: 330,
                            child: Padding(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 4,
                              ),
                              child: _RoleCard(
                                teamId: teamId,
                                role: role,
                                roleCard: cardsByRole[role],
                                activeTeam: activeTeam,
                                radioTrace: role == 'radio_operator'
                                    ? radioTrace
                                    : const <_GridPoint>[],
                                onTap: () => onCardTap(
                                  _ExpandedCardSelection(
                                    teamId: teamId,
                                    role: role,
                                  ),
                                ),
                              ),
                            ),
                          ),
                        )
                        .toList(growable: false),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _RoleCard extends StatelessWidget {
  const _RoleCard({
    required this.teamId,
    required this.role,
    required this.roleCard,
    required this.activeTeam,
    required this.radioTrace,
    this.expanded = false,
    this.onTap,
  });

  final String teamId;
  final String role;
  final RoleCardSnapshot? roleCard;
  final bool activeTeam;
  final List<_GridPoint> radioTrace;
  final bool expanded;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final Color teamColor = _teamColors[teamId] ?? Colors.white;
    final Color roleColor = _roleColors[role] ?? Colors.white;
    final JsonMap teamState = _map(roleCard?.visibleState['team']);
    final Map<String, int> systems = _intMap(teamState['systems']);
    final List<IncomingMessage> inbox =
        roleCard?.messageInbox ?? const <IncomingMessage>[];
    final Widget card = AnimatedContainer(
      duration: const Duration(milliseconds: 350),
      curve: Curves.easeOutCubic,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(14),
        border: Border.all(
          color: roleColor.withValues(alpha: 0.62),
          width: 1.1,
        ),
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: <Color>[
            const Color(0xFF182337).withValues(alpha: 0.96),
            const Color(0xFF101728).withValues(alpha: 0.98),
          ],
        ),
        boxShadow: <BoxShadow>[
          BoxShadow(
            color: activeTeam
                ? teamColor.withValues(alpha: 0.18)
                : Colors.black38,
            blurRadius: activeTeam ? 20 : 10,
            spreadRadius: activeTeam ? 1 : 0,
          ),
        ],
      ),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(10, 10, 10, 8),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(_roleIcon(role), color: roleColor, size: 18),
                const SizedBox(width: 6),
                Expanded(
                  child: Text(
                    _roleLabel(role),
                    style: Theme.of(context).textTheme.titleMedium?.copyWith(
                      color: roleColor,
                      letterSpacing: 0.8,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                Text(
                  'T${roleCard?.turn ?? 0}',
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Colors.white70,
                    letterSpacing: 0.8,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Expanded(
              child: SingleChildScrollView(
                physics: const ClampingScrollPhysics(),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    switch (role) {
                      'captain' => _CaptainBody(
                        teamState: teamState,
                        systems: systems,
                        expanded: expanded,
                      ),
                      'first_mate' => _FirstMateBody(
                        teamState: teamState,
                        systems: systems,
                      ),
                      'engineer' => _EngineerBody(
                        teamState: teamState,
                        expanded: expanded,
                      ),
                      'radio_operator' => _RadioBody(
                        teamState: teamState,
                        trace: radioTrace,
                        expanded: expanded,
                      ),
                      _ => const SizedBox.shrink(),
                    },
                    const SizedBox(height: 8),
                    _MessageInbox(messages: inbox),
                    const SizedBox(height: 2),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );

    if (onTap == null) {
      return card;
    }
    return MouseRegion(
      cursor: SystemMouseCursors.click,
      child: GestureDetector(
        onTap: onTap,
        behavior: HitTestBehavior.opaque,
        child: card,
      ),
    );
  }
}

class _CaptainBody extends StatelessWidget {
  const _CaptainBody({
    required this.teamState,
    required this.systems,
    this.expanded = false,
  });

  final JsonMap teamState;
  final Map<String, int> systems;
  final bool expanded;

  @override
  Widget build(BuildContext context) {
    final _GridPoint? position = _pointFromDynamic(teamState['position']);
    final List<_GridPoint> trail = _pointsFromDynamic(teamState['trail']);
    final List<_GridPoint> mines = _pointsFromDynamic(teamState['mines']);
    final List<String> blocked = _stringList(
      teamState['engineer_blocked_systems'],
    );
    final List<String> moveHistory = _stringList(teamState['move_history']);
    final int health = _int(teamState['health']);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _InfoRow(label: 'Health', value: '$health / 4'),
        _InfoRow(
          label: 'Position',
          value: position == null ? '-' : '${position.x}, ${position.y}',
        ),
        _InfoRow(label: 'Trail', value: '${trail.length} cells'),
        _InfoRow(label: 'Mines', value: '${mines.length} placed'),
        if (moveHistory.isNotEmpty)
          _InfoRow(
            label: 'Course',
            value: moveHistory.take(8).toList(growable: false).join(' • '),
          ),
        const SizedBox(height: 6),
        if (expanded)
          _PanelFrame(
            title: 'Captain Route',
            child: AspectRatio(
              aspectRatio: 1,
              child: _TrailMap(
                trail: trail,
                mines: mines,
                currentPosition: position,
                fillSquareToWidth: true,
              ),
            ),
          )
        else
          SizedBox(
            height: 120,
            child: _PanelFrame(
              title: 'Captain Route',
              expandChild: true,
              child: _TrailMap(
                trail: trail,
                mines: mines,
                currentPosition: position,
              ),
            ),
          ),
        const SizedBox(height: 6),
        _ChargeTracks(title: 'Systems', systems: systems),
        if (blocked.isNotEmpty) ...<Widget>[
          const SizedBox(height: 6),
          _BadgeRow(
            label: 'Blocked',
            values: blocked,
            color: const Color(0xFFFF6A7A),
          ),
        ],
      ],
    );
  }
}

class _FirstMateBody extends StatelessWidget {
  const _FirstMateBody({required this.teamState, required this.systems});

  final JsonMap teamState;
  final Map<String, int> systems;

  @override
  Widget build(BuildContext context) {
    final List<String> blocked = _stringList(
      teamState['engineer_blocked_systems'],
    );
    final List<JsonMap> intel = _list(
      teamState['intel'],
    ).map((dynamic v) => _map(v)).toList(growable: false);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _ChargeTracks(
          title: 'Charge Tracks',
          systems: systems,
          emphasizeFull: true,
        ),
        const SizedBox(height: 8),
        if (blocked.isNotEmpty)
          _BadgeRow(
            label: 'Blocked',
            values: blocked,
            color: const Color(0xFFFF6A7A),
          ),
        if (blocked.isNotEmpty) const SizedBox(height: 8),
        SizedBox(
          height: 118,
          child: _PanelFrame(
            title: 'Recent Intel',
            expandChild: true,
            child: intel.isEmpty
                ? const _MutedText('No tactical intel yet.')
                : ListView.builder(
                    padding: EdgeInsets.zero,
                    physics: const ClampingScrollPhysics(),
                    itemCount: math.min(4, intel.length),
                    itemBuilder: (BuildContext context, int index) {
                      final JsonMap row = intel[intel.length - 1 - index];
                      final String type = _string(
                        row['type'],
                        fallback: 'event',
                      );
                      return Padding(
                        padding: const EdgeInsets.symmetric(vertical: 2),
                        child: Text(
                          '${type.toUpperCase()}  ${_intelSummary(row)}',
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: Theme.of(context).textTheme.bodySmall
                              ?.copyWith(color: Colors.white, height: 1.2),
                        ),
                      );
                    },
                  ),
          ),
        ),
      ],
    );
  }
}

class _EngineerBody extends StatelessWidget {
  const _EngineerBody({required this.teamState, this.expanded = false});

  final JsonMap teamState;
  final bool expanded;

  @override
  Widget build(BuildContext context) {
    final JsonMap panels = _map(teamState['engineer_panels']);
    final Set<String> blocked = _stringList(
      teamState['engineer_blocked_systems'],
    ).toSet();
    final Map<String, Set<String>> crossedByDirection = <String, Set<String>>{
      for (final String direction in _engineerDirections)
        direction: _stringList(panels[direction]).toSet(),
    };
    final int health = _int(teamState['health']);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _InfoRow(label: 'Hull', value: '$health / 4'),
        const SizedBox(height: 4),
        SizedBox(
          height: expanded ? 372 : 186,
          child: _PanelFrame(
            title: 'Boat Parts & Connections',
            expandChild: true,
            child: _EngineerConnectionBoard(
              crossedByDirection: crossedByDirection,
              blockedTracks: blocked,
              expanded: expanded,
            ),
          ),
        ),
        const SizedBox(height: 6),
        _BadgeRow(
          label: 'Blocked',
          values: blocked.isEmpty
              ? const <String>['none']
              : blocked.toList(growable: false),
          color: blocked.isEmpty
              ? const Color(0xFF8FFF9E)
              : const Color(0xFFFF6A7A),
        ),
      ],
    );
  }
}

class _RadioBody extends StatelessWidget {
  const _RadioBody({
    required this.teamState,
    required this.trace,
    this.expanded = false,
  });

  final JsonMap teamState;
  final List<_GridPoint> trace;
  final bool expanded;

  @override
  Widget build(BuildContext context) {
    final int hypothesisCount = _int(teamState['enemy_hypothesis_count']);
    final int? enemySector = _nullableInt(teamState['enemy_surface_sector']);
    final int trackedMoves = math.max(0, trace.length - 1);
    final List<_GridPoint> hypotheses = _pointsFromDynamic(
      teamState['enemy_hypotheses'],
    );
    final List<JsonMap> intel = _list(
      teamState['intel'],
    ).map((dynamic row) => _map(row)).toList(growable: false);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _InfoRow(label: 'Candidates', value: '$hypothesisCount'),
        _InfoRow(label: 'Tracked Moves', value: '$trackedMoves'),
        _InfoRow(
          label: 'Surface Sector',
          value: enemySector == null ? '-' : '$enemySector',
        ),
        const SizedBox(height: 6),
        if (expanded)
          _PanelFrame(
            title: 'Enemy Search Map',
            child: AspectRatio(
              aspectRatio: 1,
              child: _HypothesisMap(
                hypotheses: hypotheses,
                trace: trace,
                fillSquareToWidth: true,
              ),
            ),
          )
        else
          SizedBox(
            height: 120,
            child: _PanelFrame(
              title: 'Enemy Search Map',
              expandChild: true,
              child: _HypothesisMap(hypotheses: hypotheses, trace: trace),
            ),
          ),
        const SizedBox(height: 6),
        _PanelFrame(
          title: 'Radio Notes',
          child: intel.isEmpty
              ? const _MutedText('No signal intelligence yet.')
              : Text(
                  _intelSummary(intel.last),
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: Theme.of(
                    context,
                  ).textTheme.bodySmall?.copyWith(color: Colors.white),
                ),
        ),
      ],
    );
  }
}

class _StateBoard extends StatelessWidget {
  const _StateBoard({required this.snapshot});

  final SpectatorSnapshot snapshot;

  @override
  Widget build(BuildContext context) {
    final JsonMap board = snapshot.boardState;
    final int forcedTurns = _int(board['forced_turns_remaining']);
    final String forcedTeam = _string(board['forced_turn_team_id']);
    final List<JsonMap> cleanupEvents =
        snapshot.lastTurn?.outcomeEvents
            .where((JsonMap event) {
              final String type = _string(event['type']);
              return type == 'surface' || type == 'engineer_clear';
            })
            .toList(growable: false) ??
        const <JsonMap>[];

    return _PanelFrame(
      title: 'Command Board',
      expandChild: true,
      child: SingleChildScrollView(
        physics: const ClampingScrollPhysics(),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _InfoRow(label: 'Status', value: snapshot.status),
            _InfoRow(
              label: 'Turn',
              value: '${snapshot.turnIndex} / ${snapshot.maxTurns}',
            ),
            _InfoRow(
              label: 'Active Team',
              value: snapshot.activeTeamId.toUpperCase(),
            ),
            _InfoRow(
              label: 'Winner',
              value: snapshot.winner?.toUpperCase() ?? '-',
            ),
            _InfoRow(label: 'Terminal', value: snapshot.terminalReason ?? '-'),
            _InfoRow(
              label: 'Forced',
              value: forcedTurns > 0
                  ? '$forcedTeam ($forcedTurns left)'
                  : 'none',
            ),
            const SizedBox(height: 8),
            if (cleanupEvents.isNotEmpty)
              _PanelFrame(
                title: 'Rule Cleanup',
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: cleanupEvents
                      .map(
                        (JsonMap event) => Padding(
                          padding: const EdgeInsets.only(bottom: 3),
                          child: Text(
                            _cleanupText(event),
                            style: Theme.of(context).textTheme.bodySmall
                                ?.copyWith(color: Colors.white),
                          ),
                        ),
                      )
                      .toList(growable: false),
                ),
              ),
            if (cleanupEvents.isNotEmpty) const SizedBox(height: 8),
            _PanelFrame(
              title: 'Team Health',
              child: Column(
                children: _teamColors.keys
                    .map(
                      (String teamId) => Padding(
                        padding: const EdgeInsets.symmetric(vertical: 3),
                        child: _HealthRow(
                          teamId: teamId,
                          health: _int(
                            _map(_map(board['teams'])[teamId])['health'],
                          ),
                        ),
                      ),
                    )
                    .toList(growable: false),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _TrainingProgressPanel extends StatelessWidget {
  const _TrainingProgressPanel({required this.snapshot});

  final SpectatorSnapshot snapshot;

  @override
  Widget build(BuildContext context) {
    final TrainingStateSnapshot training = snapshot.trainingState;
    final int maxSteps = training.maxSteps <= 0 ? 1 : training.maxSteps;
    final double progress = (training.step / maxSteps).clamp(0.0, 1.0);
    final int stageMaxSteps = training.stageMaxSteps <= 0
        ? 1
        : training.stageMaxSteps;
    final double stageProgress = (training.stageStep / stageMaxSteps).clamp(
      0.0,
      1.0,
    );
    final String bestWinRate = training.bestWinRate == null
        ? '-'
        : '${(training.bestWinRate! * 100).toStringAsFixed(1)}%';
    final String loss = training.loss == null
        ? '-'
        : training.loss!.toStringAsFixed(3);
    final String winnerLog = training.episodeWinners.isEmpty
        ? '-'
        : training.episodeWinners.reversed.take(24).join(' ');
    return _PanelFrame(
      title: 'Training Job',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _InfoRow(label: 'Status', value: training.status),
          _InfoRow(label: 'Stage', value: _trainingStageLabel(training.stage)),
          _InfoRow(
            label: 'Stage Progress',
            value: '${training.stageStep} / $stageMaxSteps',
          ),
          if ((training.stageMessage ?? '').isNotEmpty)
            _InfoRow(label: 'Stage Note', value: training.stageMessage!),
          _InfoRow(label: 'Progress', value: '${training.step} / $maxSteps'),
          _InfoRow(label: 'Episodes', value: '${training.episodesCollected}'),
          _InfoRow(label: 'Loss', value: loss),
          _InfoRow(label: 'Best Win Rate', value: bestWinRate),
          _InfoRow(label: 'Winners', value: '$winnerLog  (M/B/T)'),
          if ((training.artifactPath ?? '').isNotEmpty)
            _InfoRow(label: 'Artifact', value: training.artifactPath!),
          if ((training.error ?? '').isNotEmpty)
            _InfoRow(label: 'Error', value: training.error!),
          const SizedBox(height: 4),
          LinearProgressIndicator(
            value: stageProgress <= 0 ? null : stageProgress,
            minHeight: 4,
            color: const Color(0xFFFFCF6D),
          ),
          const SizedBox(height: 6),
          LinearProgressIndicator(value: progress <= 0 ? null : progress),
        ],
      ),
    );
  }
}

class _CommunicationPanel extends StatelessWidget {
  const _CommunicationPanel({required this.lines, required this.lastTurn});

  final List<CommunicationLine> lines;
  final TurnEvent? lastTurn;

  @override
  Widget build(BuildContext context) {
    return _PanelFrame(
      title: 'Agent Communications',
      expandChild: true,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          if (lastTurn != null)
            Padding(
              padding: const EdgeInsets.only(bottom: 6),
              child: Text(
                'Latest: turn ${lastTurn!.turnIndex}, ${lastTurn!.teamId.toUpperCase()}',
                style: Theme.of(
                  context,
                ).textTheme.bodySmall?.copyWith(color: Colors.white70),
              ),
            ),
          Expanded(
            child: lines.isEmpty
                ? const _MutedText('No role-to-role messages yet.')
                : ListView.builder(
                    itemCount: lines.length,
                    itemBuilder: (BuildContext context, int index) {
                      final CommunicationLine line = lines[index];
                      final Color teamColor =
                          _teamColors[line.teamId] ?? Colors.white54;
                      return Padding(
                        padding: const EdgeInsets.symmetric(vertical: 2),
                        child: Text(
                          '[T${line.turnIndex}] ${line.teamId.toUpperCase()}  '
                          '${_roleLabel(line.fromRole)} -> ${_roleLabel(line.toRole)}  '
                          '(${line.kind})  ${line.content}',
                          style: Theme.of(context).textTheme.bodySmall
                              ?.copyWith(
                                color: teamColor.withValues(alpha: 0.9),
                                height: 1.2,
                              ),
                        ),
                      );
                    },
                  ),
          ),
        ],
      ),
    );
  }
}

class _HeaderBar extends StatelessWidget {
  const _HeaderBar({
    required this.online,
    required this.apiBaseUrl,
    required this.status,
    required this.turnIndex,
    required this.matchId,
    required this.activeTeam,
    required this.winner,
    required this.lastPullAt,
    required this.mode,
    required this.runProfile,
    required this.jobType,
  });

  final bool online;
  final String apiBaseUrl;
  final String status;
  final int turnIndex;
  final int? matchId;
  final String activeTeam;
  final String? winner;
  final DateTime? lastPullAt;
  final String mode;
  final String runProfile;
  final String jobType;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(14),
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: <Color>[Color(0xFF162035), Color(0xFF0D1422)],
        ),
        border: Border.all(color: Colors.white24),
      ),
      child: Wrap(
        runSpacing: 8,
        spacing: 10,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          Text(
            'CAPTAIN SONAR LIVE SPECTATOR',
            style: Theme.of(context).textTheme.headlineSmall?.copyWith(
              color: Colors.white,
              letterSpacing: 1.4,
            ),
          ),
          _StatusChip(
            label: online ? 'ONLINE' : 'OFFLINE',
            color: online ? const Color(0xFF8FFF9E) : const Color(0xFFFF7D8A),
          ),
          _StatusChip(label: 'MATCH ${matchId ?? '-'}', color: Colors.white70),
          _StatusChip(label: 'TURN $turnIndex', color: Colors.white70),
          _StatusChip(
            label: 'STATUS ${status.toUpperCase()}',
            color: Colors.white70,
          ),
          _StatusChip(
            label: 'ACTIVE ${activeTeam.toUpperCase()}',
            color: _teamColors[activeTeam] ?? Colors.white,
          ),
          _StatusChip(
            label: 'WINNER ${winner?.toUpperCase() ?? '-'}',
            color: Colors.white70,
          ),
          _StatusChip(
            label: 'MODE ${_modeLabel(mode).toUpperCase()}',
            color: Colors.white70,
          ),
          _StatusChip(
            label: 'PROFILE ${_runProfileLabel(runProfile).toUpperCase()}',
            color: Colors.white70,
          ),
          _StatusChip(
            label: 'JOB ${jobType.toUpperCase()}',
            color: Colors.white70,
          ),
          Text(
            'API: $apiBaseUrl',
            style: Theme.of(
              context,
            ).textTheme.bodySmall?.copyWith(color: Colors.white60),
          ),
          if (lastPullAt != null)
            Text(
              'Updated ${lastPullAt!.hour.toString().padLeft(2, '0')}:'
              '${lastPullAt!.minute.toString().padLeft(2, '0')}:'
              '${lastPullAt!.second.toString().padLeft(2, '0')}',
              style: Theme.of(
                context,
              ).textTheme.bodySmall?.copyWith(color: Colors.white60),
            ),
        ],
      ),
    );
  }
}

class _ControlRow extends StatelessWidget {
  const _ControlRow({
    required this.actionInFlight,
    required this.selectedMode,
    required this.selectedRunProfile,
    required this.runProfileEnabled,
    required this.onModeChanged,
    required this.onRunProfileChanged,
    required this.onStart,
    required this.onStop,
    required this.onRestart,
    required this.onRefresh,
  });

  final bool actionInFlight;
  final String selectedMode;
  final String selectedRunProfile;
  final bool runProfileEnabled;
  final ValueChanged<String> onModeChanged;
  final ValueChanged<String> onRunProfileChanged;
  final VoidCallback onStart;
  final VoidCallback onStop;
  final VoidCallback onRestart;
  final Future<void> Function() onRefresh;

  @override
  Widget build(BuildContext context) {
    return Wrap(
      spacing: 8,
      runSpacing: 8,
      children: <Widget>[
        SizedBox(
          width: 190,
          child: DropdownButtonFormField<String>(
            key: ValueKey<String>('mode:$selectedMode'),
            initialValue: _experimentModes.contains(selectedMode)
                ? selectedMode
                : _experimentModes.first,
            decoration: const InputDecoration(
              labelText: 'Mode',
              contentPadding: EdgeInsets.symmetric(horizontal: 10, vertical: 8),
              border: OutlineInputBorder(),
              isDense: true,
            ),
            items: _experimentModes
                .map(
                  (String mode) => DropdownMenuItem<String>(
                    value: mode,
                    child: Text(_modeLabel(mode)),
                  ),
                )
                .toList(growable: false),
            onChanged: actionInFlight
                ? null
                : (String? value) {
                    if (value != null) {
                      onModeChanged(value);
                    }
                  },
          ),
        ),
        SizedBox(
          width: 220,
          child: DropdownButtonFormField<String>(
            key: ValueKey<String>('runProfile:$selectedRunProfile'),
            initialValue: _runProfiles.contains(selectedRunProfile)
                ? selectedRunProfile
                : _runProfiles.first,
            decoration: const InputDecoration(
              labelText: 'Run Profile',
              contentPadding: EdgeInsets.symmetric(horizontal: 10, vertical: 8),
              border: OutlineInputBorder(),
              isDense: true,
            ),
            items: _runProfiles
                .map(
                  (String profile) => DropdownMenuItem<String>(
                    value: profile,
                    child: Text(_runProfileLabel(profile)),
                  ),
                )
                .toList(growable: false),
            onChanged: actionInFlight || !runProfileEnabled
                ? null
                : (String? value) {
                    if (value != null) {
                      onRunProfileChanged(value);
                    }
                  },
          ),
        ),
        _ControlButton(
          icon: Icons.play_arrow_rounded,
          label: 'Start Experiment',
          color: const Color(0xFF4AC9FF),
          busy: actionInFlight,
          onPressed: onStart,
        ),
        _ControlButton(
          icon: Icons.stop_rounded,
          label: 'Stop',
          color: const Color(0xFFFF7D8A),
          busy: actionInFlight,
          onPressed: onStop,
        ),
        _ControlButton(
          icon: Icons.restart_alt_rounded,
          label: 'Restart',
          color: const Color(0xFFFFCF6D),
          busy: actionInFlight,
          onPressed: onRestart,
        ),
        OutlinedButton.icon(
          onPressed: actionInFlight ? null : () => onRefresh(),
          icon: const Icon(Icons.sync_rounded),
          label: const Text('Refresh'),
        ),
      ],
    );
  }
}

class _ControlButton extends StatelessWidget {
  const _ControlButton({
    required this.icon,
    required this.label,
    required this.color,
    required this.busy,
    required this.onPressed,
  });

  final IconData icon;
  final String label;
  final Color color;
  final bool busy;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    return FilledButton.icon(
      onPressed: busy ? null : onPressed,
      style: FilledButton.styleFrom(
        backgroundColor: color.withValues(alpha: 0.2),
        foregroundColor: color,
        side: BorderSide(color: color.withValues(alpha: 0.65)),
      ),
      icon: busy
          ? const SizedBox(
              width: 14,
              height: 14,
              child: CircularProgressIndicator(strokeWidth: 2),
            )
          : Icon(icon),
      label: Text(label),
    );
  }
}

class _MessageInbox extends StatelessWidget {
  const _MessageInbox({required this.messages});

  final List<IncomingMessage> messages;

  @override
  Widget build(BuildContext context) {
    return _PanelFrame(
      title: 'Inbox',
      child: messages.isEmpty
          ? const _MutedText('No incoming messages.')
          : Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: messages
                  .take(3)
                  .map(
                    (IncomingMessage message) => Padding(
                      padding: const EdgeInsets.symmetric(vertical: 1.4),
                      child: Text(
                        '${_roleLabel(message.fromRole)}: ${message.content}',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: Theme.of(
                          context,
                        ).textTheme.bodySmall?.copyWith(color: Colors.white),
                      ),
                    ),
                  )
                  .toList(growable: false),
            ),
    );
  }
}

class _PanelFrame extends StatelessWidget {
  const _PanelFrame({
    required this.title,
    required this.child,
    this.expandChild = false,
  });

  final String title;
  final Widget child;
  final bool expandChild;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.fromLTRB(8, 6, 8, 6),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(9),
        border: Border.all(color: Colors.white12),
        color: const Color(0xFF0C1321).withValues(alpha: 0.55),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            title.toUpperCase(),
            style: Theme.of(context).textTheme.bodySmall?.copyWith(
              color: Colors.white70,
              letterSpacing: 0.9,
            ),
          ),
          const SizedBox(height: 4),
          if (expandChild) Expanded(child: child) else child,
        ],
      ),
    );
  }
}

class _ChargeTracks extends StatelessWidget {
  const _ChargeTracks({
    required this.title,
    required this.systems,
    this.emphasizeFull = false,
  });

  final String title;
  final Map<String, int> systems;
  final bool emphasizeFull;

  @override
  Widget build(BuildContext context) {
    return _PanelFrame(
      title: title,
      child: Column(
        children: _systemsOrder
            .map((String system) {
              final int threshold = _systemThresholds[system] ?? 1;
              final int charge = systems[system] ?? 0;
              final bool full = charge >= threshold;
              final Color fillColor = full && emphasizeFull
                  ? const Color(0xFFFFCF6D)
                  : (full ? const Color(0xFF8FFF9E) : const Color(0xFF4AC9FF));
              final Widget chargeDots = Wrap(
                spacing: 4,
                runSpacing: 4,
                children: List<Widget>.generate(
                  threshold,
                  (int index) => AnimatedContainer(
                    duration: const Duration(milliseconds: 260),
                    width: 14,
                    height: 10,
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(2),
                      border: Border.all(
                        color: fillColor.withValues(alpha: 0.5),
                      ),
                      color: index < charge ? fillColor : Colors.white10,
                    ),
                  ),
                ),
              );
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 1.8),
                child: LayoutBuilder(
                  builder: (BuildContext context, BoxConstraints constraints) {
                    final bool compact = constraints.maxWidth < 210;
                    if (compact) {
                      return Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: <Widget>[
                          Row(
                            children: <Widget>[
                              Expanded(
                                child: Text(
                                  system.toUpperCase(),
                                  style: Theme.of(context).textTheme.bodySmall
                                      ?.copyWith(color: Colors.white70),
                                  overflow: TextOverflow.ellipsis,
                                ),
                              ),
                              const SizedBox(width: 6),
                              Text(
                                '$charge/$threshold',
                                style: Theme.of(context).textTheme.bodySmall
                                    ?.copyWith(color: fillColor),
                              ),
                            ],
                          ),
                          const SizedBox(height: 3),
                          chargeDots,
                        ],
                      );
                    }
                    return Row(
                      children: <Widget>[
                        SizedBox(
                          width: 68,
                          child: Text(
                            system.toUpperCase(),
                            style: Theme.of(context).textTheme.bodySmall
                                ?.copyWith(color: Colors.white70),
                            overflow: TextOverflow.ellipsis,
                          ),
                        ),
                        Expanded(child: chargeDots),
                        const SizedBox(width: 4),
                        Text(
                          '$charge/$threshold',
                          style: Theme.of(
                            context,
                          ).textTheme.bodySmall?.copyWith(color: fillColor),
                        ),
                      ],
                    );
                  },
                ),
              );
            })
            .toList(growable: false),
      ),
    );
  }
}

double _engineerNodeCenterX(
  double panelWidth,
  double normalizedX,
  double nodeSize,
) {
  final double edgePadding = math.max(6, nodeSize * 0.56);
  final double usableWidth = math.max(1, panelWidth - (edgePadding * 2));
  return edgePadding + (normalizedX * usableWidth);
}

double _engineerNodeCenterY(
  double panelHeight,
  double normalizedY,
  double nodeSize,
) {
  final double edgePadding = math.max(6, nodeSize * 0.6);
  final double usableHeight = math.max(1, panelHeight - (edgePadding * 2));
  return edgePadding + (normalizedY * usableHeight);
}

class _EngineerConnectionBoard extends StatelessWidget {
  const _EngineerConnectionBoard({
    required this.crossedByDirection,
    required this.blockedTracks,
    this.expanded = false,
  });

  final Map<String, Set<String>> crossedByDirection;
  final Set<String> blockedTracks;
  final bool expanded;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        SizedBox(height: expanded ? 3 : 4),
        Row(
          children: _engineerDirections
              .map(
                (String direction) => Expanded(
                  child: Text(
                    _directionLabel(direction),
                    textAlign: TextAlign.center,
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      color: Colors.white70,
                      letterSpacing: 1.0,
                    ),
                  ),
                ),
              )
              .toList(growable: false),
        ),
        SizedBox(height: expanded ? 6 : 4),
        Expanded(
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final double nodeSize = _nodeSizeFor(constraints);
              return Stack(
                children: <Widget>[
                  CustomPaint(
                    size: Size.infinite,
                    painter: _EngineerConnectionPainter(
                      strokeScale: expanded ? 1.12 : 1,
                      nodeSize: nodeSize,
                    ),
                  ),
                  ..._buildPartNodes(constraints, nodeSize: nodeSize),
                ],
              );
            },
          ),
        ),
        SizedBox(height: expanded ? 8 : 6),
        Row(
          children: _engineerDirections
              .map(
                (String direction) => Expanded(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 2),
                    child: _EngineerTrackStrip(
                      direction: direction,
                      crossedNodeIds:
                          crossedByDirection[direction] ?? const <String>{},
                      blockedTracks: blockedTracks,
                      expanded: expanded,
                    ),
                  ),
                ),
              )
              .toList(growable: false),
        ),
      ],
    );
  }

  double _nodeSizeFor(BoxConstraints constraints) {
    const double panelGap = 4;
    final double panelWidth = math.max(
      0,
      (constraints.maxWidth - (panelGap * 3)) / 4,
    );
    final double panelHeight = constraints.maxHeight;
    final double baseSize = expanded ? 30 : 20;
    final double widthBound = panelWidth * (expanded ? 0.26 : 0.23);
    final double heightBound = panelHeight * (expanded ? 0.25 : 0.22);
    return math.max(11, math.min(baseSize, math.min(widthBound, heightBound)));
  }

  List<Widget> _buildPartNodes(
    BoxConstraints constraints, {
    required double nodeSize,
  }) {
    const double panelGap = 4;
    final double panelWidth = math.max(
      0,
      (constraints.maxWidth - (panelGap * 3)) / 4,
    );
    final double panelHeight = constraints.maxHeight;
    final Map<String, int> directionIndex = <String, int>{
      for (int i = 0; i < _engineerDirections.length; i++)
        _engineerDirections[i]: i,
    };

    return _engineerCardNodes.entries
        .map((MapEntry<String, _EngineerCardNodeSpec> entry) {
          final List<String> keyParts = entry.key.split('.');
          final String direction = keyParts.first;
          final int index = directionIndex[direction] ?? 0;
          final _EngineerCardNodeSpec node = entry.value;
          final double centerX = _engineerNodeCenterX(
            panelWidth,
            node.x,
            nodeSize,
          );
          final double centerY = _engineerNodeCenterY(
            panelHeight,
            node.y,
            nodeSize,
          );
          final double left =
              (index * (panelWidth + panelGap)) + centerX - (nodeSize / 2);
          final double top = centerY - (nodeSize / 2);
          final Set<String> crossed =
              crossedByDirection[direction] ?? const <String>{};

          return Positioned(
            left: left,
            top: top,
            width: nodeSize,
            height: nodeSize,
            child: _EngineerPartNode(
              track: node.track,
              crossed: crossed.contains(entry.key),
              blocked: blockedTracks.contains(node.track),
            ),
          );
        })
        .toList(growable: false);
  }
}

class _EngineerConnectionPainter extends CustomPainter {
  const _EngineerConnectionPainter({
    this.strokeScale = 1,
    required this.nodeSize,
  });

  final double strokeScale;
  final double nodeSize;

  @override
  void paint(Canvas canvas, Size size) {
    const double panelGap = 4;
    final double panelWidth = math.max(0, (size.width - (panelGap * 3)) / 4);
    final double panelHeight = size.height;

    final Paint panelFill = Paint()
      ..color = const Color(0xFF111A2D).withValues(alpha: 0.55);
    final Paint panelStroke = Paint()
      ..color = Colors.white24
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.0;

    for (int i = 0; i < _engineerDirections.length; i++) {
      final Rect panelRect = Rect.fromLTWH(
        i * (panelWidth + panelGap),
        0,
        panelWidth,
        panelHeight,
      );
      final RRect rr = RRect.fromRectAndRadius(
        panelRect,
        const Radius.circular(6),
      );
      canvas.drawRRect(rr, panelFill);
      canvas.drawRRect(rr, panelStroke);
    }

    final Map<String, Offset> points = <String, Offset>{};
    final Map<String, int> directionIndex = <String, int>{
      for (int i = 0; i < _engineerDirections.length; i++)
        _engineerDirections[i]: i,
    };
    for (final MapEntry<String, _EngineerCardNodeSpec> entry
        in _engineerCardNodes.entries) {
      final List<String> keyParts = entry.key.split('.');
      final String direction = keyParts.first;
      final int index = directionIndex[direction] ?? 0;
      final _EngineerCardNodeSpec node = entry.value;
      final double centerX = _engineerNodeCenterX(panelWidth, node.x, nodeSize);
      final double centerY = _engineerNodeCenterY(
        panelHeight,
        node.y,
        nodeSize,
      );
      points[entry.key] = Offset(
        (index * (panelWidth + panelGap)) + centerX,
        centerY,
      );
    }

    void drawPath(List<Offset> vertices, Color color, double width) {
      if (vertices.length < 2) {
        return;
      }
      final Paint paint = Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = width
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round;
      final Path path = Path()..moveTo(vertices.first.dx, vertices.first.dy);
      for (int i = 1; i < vertices.length; i++) {
        path.lineTo(vertices[i].dx, vertices[i].dy);
      }
      canvas.drawPath(path, paint);
    }

    void connect(String from, String to, Color color, double width) {
      final Offset? a = points[from];
      final Offset? b = points[to];
      if (a == null || b == null) {
        return;
      }
      drawPath(<Offset>[a, b], color, width);
    }

    const Color greyGroupLine = Color(0xFFD7DEE8);
    const Color blueGroupLine = Color(0xFF8570FF);
    const Color lightBlueGroupLine = Color(0xFFBFD7FF);

    // Group 1 (grey): all W nodes + red E node.
    connect('W.top_torpedo', 'W.top_mine', greyGroupLine, 2.1 * strokeScale);
    connect('W.top_mine', 'W.top_sonar', greyGroupLine, 2.1 * strokeScale);

    // Group 2 (blue): all N nodes + green E node.
    connect('N.top_mine', 'N.top_torpedo', blueGroupLine, 2.4 * strokeScale);
    connect('N.top_torpedo', 'N.top_sonar', blueGroupLine, 2.4 * strokeScale);

    // Group 3 (light-blue): all S nodes + yellow E node.
    connect('S.top_sonar', 'S.top_mine', lightBlueGroupLine, 2.1 * strokeScale);
    connect(
      'S.top_mine',
      'S.top_torpedo',
      lightBlueGroupLine,
      2.1 * strokeScale,
    );
    connect(
      'S.top_torpedo',
      'E.top_silence',
      lightBlueGroupLine,
      2.1 * strokeScale,
    );

    final Offset? nMine = points['N.top_mine'];
    final Offset? eSonar = points['E.top_sonar'];
    if (nMine != null && eSonar != null) {
      final double yTop = math.max(8, math.min(nMine.dy, eSonar.dy) - 18);
      drawPath(
        <Offset>[
          nMine,
          Offset(nMine.dx, yTop),
          Offset(eSonar.dx, yTop),
          eSonar,
        ],
        blueGroupLine,
        2.4 * strokeScale,
      );
    }

    final Offset? wTorpedo = points['W.top_torpedo'];
    final Offset? eTorpedo = points['E.top_torpedo'];
    if (wTorpedo != null && eTorpedo != null) {
      final double leftX = math.max(6, wTorpedo.dx - 24);
      final double rightX = math.min(size.width - 6, eTorpedo.dx + 12);
      final double yBottom = size.height * 0.76;
      drawPath(
        <Offset>[
          wTorpedo,
          Offset(leftX, wTorpedo.dy),
          Offset(leftX, yBottom),
          Offset(rightX, yBottom),
          Offset(rightX, eTorpedo.dy),
          eTorpedo,
        ],
        greyGroupLine,
        2.4 * strokeScale,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _EngineerConnectionPainter oldDelegate) =>
      oldDelegate.strokeScale != strokeScale ||
      oldDelegate.nodeSize != nodeSize;
}

class _EngineerPartNode extends StatelessWidget {
  const _EngineerPartNode({
    required this.track,
    required this.crossed,
    required this.blocked,
  });

  final String track;
  final bool crossed;
  final bool blocked;

  @override
  Widget build(BuildContext context) {
    final Color baseColor = _trackColor(track);
    final Color borderColor = blocked ? const Color(0xFFFF7D8A) : baseColor;
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double nodeSide = math.max(
          1,
          math.min(constraints.maxWidth, constraints.maxHeight),
        );
        final double coreSize = math.max(4, math.min(8, nodeSide * 0.28));
        return Stack(
          children: <Widget>[
            AnimatedContainer(
              duration: const Duration(milliseconds: 260),
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                border: Border.all(
                  color: borderColor.withValues(alpha: 0.8),
                  width: math.max(1.2, nodeSide * 0.07),
                ),
                color: crossed
                    ? borderColor.withValues(alpha: 0.28)
                    : baseColor.withValues(alpha: 0.12),
                boxShadow: <BoxShadow>[
                  BoxShadow(
                    color: borderColor.withValues(alpha: 0.26),
                    blurRadius: math.max(6, nodeSide * 0.34),
                    spreadRadius: 0.4,
                  ),
                ],
              ),
            ),
            Center(
              child: Container(
                width: coreSize,
                height: coreSize,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: borderColor.withValues(alpha: 0.95),
                ),
              ),
            ),
            if (crossed)
              Positioned.fill(
                child: CustomPaint(painter: _CrossPainter(color: borderColor)),
              ),
          ],
        );
      },
    );
  }
}

class _EngineerTrackStrip extends StatelessWidget {
  const _EngineerTrackStrip({
    required this.direction,
    required this.crossedNodeIds,
    required this.blockedTracks,
    required this.expanded,
  });

  final String direction;
  final Set<String> crossedNodeIds;
  final Set<String> blockedTracks;
  final bool expanded;

  @override
  Widget build(BuildContext context) {
    final List<MapEntry<String, _EngineerCardNodeSpec>> lowerNodes =
        _engineerCardNodes.entries
            .where((MapEntry<String, _EngineerCardNodeSpec> entry) {
              final List<String> keyParts = entry.key.split('.');
              return keyParts.isNotEmpty &&
                  keyParts.first == direction &&
                  entry.key.contains('.lower_');
            })
            .toList(growable: false)
          ..sort((a, b) => a.value.x.compareTo(b.value.x));

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 2),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(6),
        border: Border.all(color: Colors.white24),
        color: const Color(0xFF0C1321).withValues(alpha: 0.62),
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final double targetNodeSize = expanded ? 30 : 20;
          final int nodeCount = math.max(1, lowerNodes.length);
          final double availableForNodes = math.max(
            16,
            constraints.maxWidth - 24,
          );
          final double nodeSize = math.max(
            11,
            math.min(
              targetNodeSize,
              (availableForNodes - ((nodeCount - 1) * 6)) / nodeCount,
            ),
          );

          return Row(
            children: <Widget>[
              SizedBox(
                width: 14,
                child: Text(
                  direction,
                  textAlign: TextAlign.center,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Colors.white70,
                    fontSize: expanded ? 11 : 10.2,
                    letterSpacing: 0.9,
                  ),
                ),
              ),
              const SizedBox(width: 4),
              Expanded(
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: lowerNodes
                      .map((MapEntry<String, _EngineerCardNodeSpec> entry) {
                        final _EngineerCardNodeSpec spec = entry.value;
                        return Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 3),
                          child: SizedBox(
                            width: nodeSize,
                            height: nodeSize,
                            child: _EngineerPartNode(
                              track: spec.track,
                              crossed: crossedNodeIds.contains(entry.key),
                              blocked: blockedTracks.contains(spec.track),
                            ),
                          ),
                        );
                      })
                      .toList(growable: false),
                ),
              ),
            ],
          );
        },
      ),
    );
  }
}

class _TrailMap extends StatelessWidget {
  const _TrailMap({
    required this.trail,
    required this.mines,
    required this.currentPosition,
    this.fillSquareToWidth = false,
  });

  final List<_GridPoint> trail;
  final List<_GridPoint> mines;
  final _GridPoint? currentPosition;
  final bool fillSquareToWidth;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double side = fillSquareToWidth
            ? math.max(1, constraints.maxWidth)
            : math.max(
                1,
                math.min(constraints.maxWidth, constraints.maxHeight),
              );
        return Center(
          child: SizedBox.square(
            dimension: side,
            child: CustomPaint(
              painter: _TrailPainter(
                trail: trail,
                mines: mines,
                currentPosition: currentPosition,
                expandedView: fillSquareToWidth,
              ),
            ),
          ),
        );
      },
    );
  }
}

class _HypothesisMap extends StatelessWidget {
  const _HypothesisMap({
    required this.hypotheses,
    required this.trace,
    this.fillSquareToWidth = false,
  });

  final List<_GridPoint> hypotheses;
  final List<_GridPoint> trace;
  final bool fillSquareToWidth;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double side = fillSquareToWidth
            ? math.max(1, constraints.maxWidth)
            : math.max(
                1,
                math.min(constraints.maxWidth, constraints.maxHeight),
              );
        return Center(
          child: SizedBox.square(
            dimension: side,
            child: CustomPaint(
              painter: _HypothesisPainter(
                hypotheses: hypotheses,
                trace: trace,
                expandedView: fillSquareToWidth,
              ),
            ),
          ),
        );
      },
    );
  }
}

class _TrailPainter extends CustomPainter {
  _TrailPainter({
    required this.trail,
    required this.mines,
    required this.currentPosition,
    required this.expandedView,
  });

  final List<_GridPoint> trail;
  final List<_GridPoint> mines;
  final _GridPoint? currentPosition;
  final bool expandedView;

  @override
  void paint(Canvas canvas, Size size) {
    const double tickBaseSize = 8;
    final double tickScale = expandedView ? 3 : 1;
    const double sectorBaseSize = 16;
    final double tickFontSize = tickBaseSize * tickScale;
    final double sectorFontSize = sectorBaseSize * (expandedView ? 2 : 0.5);
    final EdgeInsets mapInsets = EdgeInsets.fromLTRB(
      tickFontSize * 1.7,
      tickFontSize * 1.2,
      6,
      6,
    );
    final List<_GridPoint> points = <_GridPoint>[
      ...trail,
      ...mines,
      ...?_nullablePointList(currentPosition),
    ];
    final _GridBounds bounds = _bounds(points, minimumCells: 10);
    _drawGrid(
      canvas,
      size,
      bounds,
      baseColor: const Color(0xFF4AC9FF).withValues(alpha: 0.22),
      insets: mapInsets,
    );
    _drawSectorSeparators(
      canvas,
      size,
      bounds,
      insets: mapInsets,
      color: const Color(0x88D7EAFF),
      strokeWidth: expandedView ? 3.2 : 2.4,
    );
    _drawSectorNumbers(
      canvas,
      size,
      bounds,
      insets: mapInsets,
      fontSize: sectorFontSize,
    );
    _drawAxisTicks(
      canvas,
      size,
      bounds,
      insets: mapInsets,
      fontSize: tickFontSize,
    );

    if (mines.isNotEmpty) {
      final Paint mineCorePaint = Paint()
        ..color = const Color(0xFFFFB24A)
        ..style = PaintingStyle.fill;
      final Paint mineRingPaint = Paint()
        ..color = const Color(0xFFFFD58E).withValues(alpha: 0.95)
        ..style = PaintingStyle.stroke
        ..strokeWidth = expandedView ? 1.5 : 1.2;
      final double mineRadius = expandedView ? 4.2 : 3.2;
      final double mineRingRadius = expandedView ? 7.1 : 5.5;
      final double crossHalf = expandedView ? 2.2 : 1.8;
      final Paint crossPaint = Paint()
        ..color = const Color(0x33201000)
        ..style = PaintingStyle.stroke
        ..strokeWidth = expandedView ? 1.0 : 0.8
        ..strokeCap = StrokeCap.round;
      for (final _GridPoint mine in mines) {
        final Offset center = _cellToCanvas(
          mine,
          bounds,
          size,
          insets: mapInsets,
        );
        canvas.drawCircle(center, mineRingRadius, mineRingPaint);
        canvas.drawCircle(center, mineRadius, mineCorePaint);
        canvas.drawLine(
          Offset(center.dx - crossHalf, center.dy - crossHalf),
          Offset(center.dx + crossHalf, center.dy + crossHalf),
          crossPaint,
        );
        canvas.drawLine(
          Offset(center.dx + crossHalf, center.dy - crossHalf),
          Offset(center.dx - crossHalf, center.dy + crossHalf),
          crossPaint,
        );
      }
    }

    if (trail.isNotEmpty) {
      final Path path = Path();
      for (int i = 0; i < trail.length; i++) {
        final Offset cell = _cellToCanvas(
          trail[i],
          bounds,
          size,
          insets: mapInsets,
        );
        if (i == 0) {
          path.moveTo(cell.dx, cell.dy);
        } else {
          path.lineTo(cell.dx, cell.dy);
        }
      }
      final Paint pathPaint = Paint()
        ..color = const Color(0xFF4AC9FF)
        ..strokeWidth = 2.1
        ..style = PaintingStyle.stroke;
      canvas.drawPath(path, pathPaint);
    }

    if (currentPosition != null) {
      final Offset marker = _cellToCanvas(
        currentPosition!,
        bounds,
        size,
        insets: mapInsets,
      );
      final Paint markerPaint = Paint()..color = const Color(0xFF8FFF9E);
      canvas.drawCircle(marker, 4.8, markerPaint);
      canvas.drawCircle(
        marker,
        8.5,
        Paint()
          ..color = const Color(0xFF8FFF9E).withValues(alpha: 0.3)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.3,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _TrailPainter oldDelegate) {
    return oldDelegate.trail != trail ||
        oldDelegate.mines != mines ||
        oldDelegate.currentPosition != currentPosition ||
        oldDelegate.expandedView != expandedView;
  }
}

class _HypothesisPainter extends CustomPainter {
  _HypothesisPainter({
    required this.hypotheses,
    required this.trace,
    required this.expandedView,
  });

  final List<_GridPoint> hypotheses;
  final List<_GridPoint> trace;
  final bool expandedView;

  @override
  void paint(Canvas canvas, Size size) {
    final List<_GridPoint> renderTrace = _orthogonalTrace(trace);
    const double tickBaseSize = 8;
    final double tickScale = expandedView ? 3 : 1;
    const double sectorBaseSize = 16;
    final double tickFontSize = tickBaseSize * tickScale;
    final double sectorFontSize = sectorBaseSize * (expandedView ? 2 : 0.5);
    final EdgeInsets mapInsets = EdgeInsets.fromLTRB(
      tickFontSize * 1.7,
      tickFontSize * 1.2,
      6,
      6,
    );
    final _GridBounds bounds = _bounds(<_GridPoint>[
      ...hypotheses,
      ...renderTrace,
    ], minimumCells: 10);
    _drawGrid(
      canvas,
      size,
      bounds,
      baseColor: const Color(0xFFFF8DD4).withValues(alpha: 0.2),
      insets: mapInsets,
    );
    _drawSectorSeparators(
      canvas,
      size,
      bounds,
      insets: mapInsets,
      color: const Color(0x88FFD0E9),
      strokeWidth: expandedView ? 3.2 : 2.4,
    );
    _drawSectorNumbers(
      canvas,
      size,
      bounds,
      insets: mapInsets,
      fontSize: sectorFontSize,
    );
    _drawAxisTicks(
      canvas,
      size,
      bounds,
      insets: mapInsets,
      fontSize: tickFontSize,
    );

    final Paint dotPaint = Paint()
      ..color = const Color(0xFFFFCF6D).withValues(alpha: 0.72);
    for (final _GridPoint p in hypotheses) {
      canvas.drawCircle(
        _cellToCanvas(p, bounds, size, insets: mapInsets),
        2.2,
        dotPaint,
      );
    }

    if (renderTrace.length >= 2) {
      final Path path = Path();
      for (int i = 0; i < renderTrace.length; i++) {
        final Offset o = _cellToCanvas(
          renderTrace[i],
          bounds,
          size,
          insets: mapInsets,
        );
        if (i == 0) {
          path.moveTo(o.dx, o.dy);
        } else {
          path.lineTo(o.dx, o.dy);
        }
      }
      canvas.drawPath(
        path,
        Paint()
          ..color = const Color(0xFFFF8DD4)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.8,
      );
    }

    if (renderTrace.isNotEmpty) {
      final Offset current = _cellToCanvas(
        renderTrace.last,
        bounds,
        size,
        insets: mapInsets,
      );
      canvas.drawCircle(current, 4.3, Paint()..color = const Color(0xFFFF8DD4));
    }
  }

  @override
  bool shouldRepaint(covariant _HypothesisPainter oldDelegate) {
    return oldDelegate.hypotheses != hypotheses ||
        oldDelegate.trace != trace ||
        oldDelegate.expandedView != expandedView;
  }
}

class _CrossPainter extends CustomPainter {
  _CrossPainter({required this.color});

  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final Paint paint = Paint()
      ..color = color
      ..strokeWidth = 1.5
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(
      Offset(3, 3),
      Offset(size.width - 3, size.height - 3),
      paint,
    );
    canvas.drawLine(
      Offset(size.width - 3, 3),
      Offset(3, size.height - 3),
      paint,
    );
  }

  @override
  bool shouldRepaint(covariant _CrossPainter oldDelegate) =>
      oldDelegate.color != color;
}

class _HealthRow extends StatelessWidget {
  const _HealthRow({required this.teamId, required this.health});

  final String teamId;
  final int health;

  @override
  Widget build(BuildContext context) {
    final Color color = _teamColors[teamId] ?? Colors.white;
    final List<Widget> healthCells = List<Widget>.generate(
      4,
      (int index) => Padding(
        padding: EdgeInsets.only(right: index == 3 ? 0 : 4),
        child: Container(
          width: 14,
          height: 10,
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(2),
            border: Border.all(color: color.withValues(alpha: 0.5)),
            color: index < health ? color : Colors.white10,
          ),
        ),
      ),
    );
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool compact = constraints.maxWidth < 130;
        if (compact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                teamId.toUpperCase(),
                style: Theme.of(
                  context,
                ).textTheme.bodySmall?.copyWith(color: color),
              ),
              const SizedBox(height: 4),
              Wrap(spacing: 4, runSpacing: 4, children: healthCells),
            ],
          );
        }
        return Row(
          children: <Widget>[
            SizedBox(
              width: 42,
              child: Text(
                teamId.toUpperCase(),
                style: Theme.of(
                  context,
                ).textTheme.bodySmall?.copyWith(color: color),
              ),
            ),
            Expanded(
              child: FittedBox(
                fit: BoxFit.scaleDown,
                alignment: Alignment.centerLeft,
                child: Row(children: healthCells),
              ),
            ),
          ],
        );
      },
    );
  }
}

class _StatusChip extends StatelessWidget {
  const _StatusChip({required this.label, required this.color});

  final String label;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.16),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: color.withValues(alpha: 0.6)),
      ),
      child: Text(
        label,
        style: Theme.of(context).textTheme.bodySmall?.copyWith(
          color: color,
          letterSpacing: 0.8,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}

class _InfoRow extends StatelessWidget {
  const _InfoRow({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 1.2),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final TextStyle? labelStyle = Theme.of(
            context,
          ).textTheme.bodySmall?.copyWith(color: Colors.white60);
          final TextStyle? valueStyle = Theme.of(
            context,
          ).textTheme.bodySmall?.copyWith(color: Colors.white);
          final bool compact = constraints.maxWidth < 195;
          if (compact) {
            return Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  '$label:',
                  style: labelStyle,
                  overflow: TextOverflow.ellipsis,
                ),
                Text(
                  value,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: valueStyle,
                ),
              ],
            );
          }
          return Row(
            children: <Widget>[
              SizedBox(
                width: 74,
                child: Text(
                  '$label:',
                  style: labelStyle,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              Expanded(
                child: Text(
                  value,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: valueStyle,
                ),
              ),
            ],
          );
        },
      ),
    );
  }
}

class _BadgeRow extends StatelessWidget {
  const _BadgeRow({
    required this.label,
    required this.values,
    required this.color,
  });

  final String label;
  final List<String> values;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Wrap(
      spacing: 6,
      runSpacing: 6,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        Text(
          '$label:',
          style: Theme.of(
            context,
          ).textTheme.bodySmall?.copyWith(color: Colors.white60),
        ),
        ...values.map(
          (String value) => Container(
            padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 3),
            decoration: BoxDecoration(
              borderRadius: BorderRadius.circular(11),
              color: color.withValues(alpha: 0.16),
              border: Border.all(color: color.withValues(alpha: 0.65)),
            ),
            child: Text(
              value.toUpperCase(),
              style: Theme.of(
                context,
              ).textTheme.bodySmall?.copyWith(color: color, fontSize: 10.4),
            ),
          ),
        ),
      ],
    );
  }
}

class _MutedText extends StatelessWidget {
  const _MutedText(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Text(
      text,
      style: Theme.of(
        context,
      ).textTheme.bodySmall?.copyWith(color: Colors.white54),
    );
  }
}

class _ErrorBanner extends StatelessWidget {
  const _ErrorBanner({required this.message});

  final String message;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(10),
        color: const Color(0xFFFF7D8A).withValues(alpha: 0.14),
        border: Border.all(
          color: const Color(0xFFFF7D8A).withValues(alpha: 0.55),
        ),
      ),
      child: Text(
        message,
        style: Theme.of(
          context,
        ).textTheme.bodySmall?.copyWith(color: const Color(0xFFFFA2AB)),
      ),
    );
  }
}

class _ExpandedRoleCardOverlay extends StatelessWidget {
  const _ExpandedRoleCardOverlay({
    required this.selection,
    required this.roleCard,
    required this.activeTeam,
    required this.radioTrace,
    required this.onClose,
  });

  final _ExpandedCardSelection selection;
  final RoleCardSnapshot? roleCard;
  final bool activeTeam;
  final List<_GridPoint> radioTrace;
  final VoidCallback onClose;

  @override
  Widget build(BuildContext context) {
    return DecoratedBox(
      decoration: const BoxDecoration(color: Color(0xB3000000)),
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: onClose,
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final bool mapRole =
                selection.role == 'captain' ||
                selection.role == 'radio_operator';
            final bool engineerRole = selection.role == 'engineer';
            final double width = math.min(
              constraints.maxWidth * (engineerRole ? 0.94 : 0.9),
              engineerRole ? 1180 : 1040,
            );
            final double height = math.min(
              constraints.maxHeight * (engineerRole || mapRole ? 0.92 : 0.86),
              engineerRole ? 900 : 800,
            );
            return Center(
              child: GestureDetector(
                onTap: () {},
                child: SizedBox(
                  width: width,
                  height: height,
                  child: Stack(
                    children: <Widget>[
                      _RoleCard(
                        teamId: selection.teamId,
                        role: selection.role,
                        roleCard: roleCard,
                        activeTeam: activeTeam,
                        radioTrace: radioTrace,
                        expanded: true,
                      ),
                      Positioned(
                        top: 8,
                        right: 8,
                        child: Row(
                          children: <Widget>[
                            Text(
                              'Press Esc',
                              style: Theme.of(context).textTheme.bodySmall
                                  ?.copyWith(color: Colors.white70),
                            ),
                            const SizedBox(width: 8),
                            IconButton(
                              onPressed: onClose,
                              icon: const Icon(
                                Icons.close_rounded,
                                color: Colors.white70,
                              ),
                              tooltip: 'Close',
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}

class _Backdrop extends StatelessWidget {
  const _Backdrop();

  @override
  Widget build(BuildContext context) {
    return DecoratedBox(
      decoration: const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: <Color>[
            Color(0xFF070C16),
            Color(0xFF050810),
            Color(0xFF101C30),
          ],
          stops: <double>[0, 0.45, 1],
        ),
      ),
      child: Stack(
        children: <Widget>[
          Positioned(
            top: -120,
            right: -80,
            child: _GlowCircle(diameter: 310, color: const Color(0xFFFF4B5D)),
          ),
          Positioned(
            bottom: -130,
            left: -90,
            child: _GlowCircle(diameter: 330, color: const Color(0xFF2AB2FF)),
          ),
          Positioned.fill(child: CustomPaint(painter: _GridBackdropPainter())),
        ],
      ),
    );
  }
}

class _GlowCircle extends StatelessWidget {
  const _GlowCircle({required this.diameter, required this.color});

  final double diameter;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: diameter,
      height: diameter,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        gradient: RadialGradient(
          colors: <Color>[
            color.withValues(alpha: 0.28),
            color.withValues(alpha: 0.02),
          ],
        ),
      ),
    );
  }
}

class _GridBackdropPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final Paint paint = Paint()
      ..color = Colors.white10
      ..strokeWidth = 0.7;
    const double spacing = 36;
    for (double x = 0; x < size.width; x += spacing) {
      canvas.drawLine(Offset(x, 0), Offset(x, size.height), paint);
    }
    for (double y = 0; y < size.height; y += spacing) {
      canvas.drawLine(Offset(0, y), Offset(size.width, y), paint);
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}

IconData _roleIcon(String role) {
  return switch (role) {
    'captain' => Icons.navigation_rounded,
    'first_mate' => Icons.tune_rounded,
    'engineer' => Icons.build_circle_outlined,
    'radio_operator' => Icons.radar_rounded,
    _ => Icons.person_rounded,
  };
}

String _roleLabel(String role) {
  return switch (role) {
    'captain' => 'Captain',
    'first_mate' => 'First Mate',
    'engineer' => 'Engineer',
    'radio_operator' => 'Radio Operator',
    'all' => 'Crew',
    _ => role,
  };
}

String _directionLabel(String direction) {
  return switch (direction) {
    'W' => '<< W',
    'N' => '^ N',
    'S' => 'v S',
    'E' => 'E >>',
    _ => direction,
  };
}

Color _trackColor(String track) {
  return switch (track) {
    'torpedo' => const Color(0xFFFF5E68),
    'sonar' => const Color(0xFF9BFF6A),
    'drone' => const Color(0xFF63D6FF),
    'mine' => const Color(0xFFFFB24A),
    'silence' => const Color(0xFFFFD56C),
    'radiation' => const Color(0xFFC9DAF9),
    _ => const Color(0xFF8FA6C8),
  };
}

String _intelSummary(JsonMap row) {
  final String type = _string(row['type']);
  if (type == 'sonar') {
    final List<dynamic> claims = _list(row['claims']);
    if (claims.isNotEmpty) {
      final List<String> claimText = claims
          .map((dynamic c) {
            final JsonMap claim = _map(c);
            return '${_string(claim['kind'])}:${_string(claim['value'])}';
          })
          .toList(growable: false);
      return claimText.join(' / ');
    }
  }
  if (type == 'drone') {
    final int? sector = _nullableInt(row['sector']);
    final bool inSector = row['in_sector'] == true;
    return 'sector ${sector ?? '-'} -> ${inSector ? 'YES' : 'NO'}';
  }
  if (type == 'track_enemy') {
    return 'candidates ${_int(row['before_count'])} -> ${_int(row['after_count'])}';
  }
  if (type == 'torpedo') {
    final int enemyDamage = _int(row['enemy_damage']);
    if (enemyDamage > 0) {
      final bool directHit = row['direct_hit'] == true;
      return directHit ? 'direct hit (2)' : 'splash hit (1)';
    }
    return 'miss';
  }
  return row.entries
      .take(3)
      .map((MapEntry<String, dynamic> e) => '${e.key}:${e.value}')
      .join(' ');
}

String _cleanupText(JsonMap event) {
  final String type = _string(event['type']);
  if (type == 'surface') {
    return 'Surface declared. Route board reset and enemy gains 3 turns.';
  }
  if (type == 'engineer_clear') {
    return 'Engineer panels cleared (${_string(event['reason'], fallback: 'cleanup')}).';
  }
  return type;
}

String _modeLabel(String mode) {
  switch (mode.toLowerCase()) {
    case 'no_rl':
      return 'No RL';
    case 'train_rl':
      return 'Train RL';
    case 'run_trained':
      return 'Run Trained';
    default:
      return mode.isEmpty ? 'No RL' : mode;
  }
}

String _runProfileLabel(String runProfile) {
  switch (runProfile.toLowerCase()) {
    case 'mirror_self_play':
      return 'Mirror Self-Play';
    case 'trained_vs_no_rl':
      return 'Trained vs No RL';
    default:
      return runProfile.isEmpty ? 'Mirror Self-Play' : runProfile;
  }
}

String _trainingStageLabel(String stage) {
  switch (stage.toLowerCase()) {
    case 'bootstrap':
      return 'Bootstrap Rollout';
    case 'sft':
      return 'SFT Warm-start';
    case 'grpo':
      return 'GRPO Optimization';
    case 'eval':
      return 'Evaluation';
    case 'finalize':
      return 'Finalize';
    case 'idle':
      return 'Idle';
    default:
      return stage.isEmpty ? 'Idle' : stage;
  }
}

String _teamBoatName(SpectatorSnapshot snapshot, String teamId) {
  final JsonMap board = snapshot.boardState;
  final JsonMap nameMap = _map(board['team_boat_names']);
  final String direct = _string(nameMap[teamId]);
  if (direct.isNotEmpty) {
    return direct;
  }
  final JsonMap teams = _map(board['teams']);
  final JsonMap teamState = _map(teams[teamId]);
  return _string(teamState['boat_name']);
}

SpectatorSnapshot _emptySnapshot() {
  return SpectatorSnapshot(
    status: 'idle',
    matchId: null,
    turnIndex: 0,
    activeTeamId: 'blue',
    winner: null,
    terminalReason: null,
    maxTurns: 0,
    boardState: <String, dynamic>{},
    cards: <String, Map<String, RoleCardSnapshot>>{},
    history: const <TurnEvent>[],
    lastTurn: null,
    mode: 'no_rl',
    runProfile: 'mirror_self_play',
    jobType: 'none',
    trainingState: TrainingStateSnapshot(
      status: 'idle',
      step: 0,
      maxSteps: 0,
      stage: 'idle',
      stageStep: 0,
      stageMaxSteps: 0,
      stageMessage: null,
      episodesCollected: 0,
      loss: null,
      bestWinRate: null,
      episodeWinners: const <String>[],
      artifactPath: null,
      error: null,
    ),
  );
}

class _GridPoint {
  const _GridPoint(this.x, this.y);

  final int x;
  final int y;

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other is _GridPoint && other.x == x && other.y == y);
  }

  @override
  int get hashCode => Object.hash(x, y);
}

class _GridBounds {
  const _GridBounds({
    required this.minX,
    required this.minY,
    required this.maxX,
    required this.maxY,
  });

  final int minX;
  final int minY;
  final int maxX;
  final int maxY;

  int get cellsWide => math.max(1, maxX - minX + 1);
  int get cellsHigh => math.max(1, maxY - minY + 1);
}

_GridBounds _bounds(List<_GridPoint> points, {required int minimumCells}) {
  if (points.isEmpty) {
    return _GridBounds(
      minX: 0,
      minY: 0,
      maxX: minimumCells - 1,
      maxY: minimumCells - 1,
    );
  }
  int minX = points.first.x;
  int maxX = points.first.x;
  int minY = points.first.y;
  int maxY = points.first.y;
  for (final _GridPoint p in points) {
    minX = math.min(minX, p.x);
    maxX = math.max(maxX, p.x);
    minY = math.min(minY, p.y);
    maxY = math.max(maxY, p.y);
  }
  maxX = math.max(maxX, minimumCells - 1);
  maxY = math.max(maxY, minimumCells - 1);
  minX = math.min(minX, 0);
  minY = math.min(minY, 0);
  return _GridBounds(minX: minX, minY: minY, maxX: maxX, maxY: maxY);
}

Rect _gridRect(Size size, EdgeInsets insets) {
  final double width = math.max(1, size.width - insets.left - insets.right);
  final double height = math.max(1, size.height - insets.top - insets.bottom);
  return Rect.fromLTWH(insets.left, insets.top, width, height);
}

Offset _cellToCanvas(
  _GridPoint p,
  _GridBounds bounds,
  Size size, {
  EdgeInsets insets = EdgeInsets.zero,
}) {
  final Rect gridRect = _gridRect(size, insets);
  final double normalizedX = (p.x - bounds.minX + 0.5) / bounds.cellsWide;
  final double normalizedY = (p.y - bounds.minY + 0.5) / bounds.cellsHigh;
  return Offset(
    gridRect.left + (normalizedX * gridRect.width),
    gridRect.top + (normalizedY * gridRect.height),
  );
}

void _drawGrid(
  Canvas canvas,
  Size size,
  _GridBounds bounds, {
  required Color baseColor,
  EdgeInsets insets = EdgeInsets.zero,
}) {
  final Rect gridRect = _gridRect(size, insets);
  final Paint gridPaint = Paint()
    ..color = baseColor
    ..strokeWidth = 0.8;
  for (int i = 0; i <= bounds.cellsWide; i++) {
    final double x = gridRect.left + (i * gridRect.width / bounds.cellsWide);
    canvas.drawLine(
      Offset(x, gridRect.top),
      Offset(x, gridRect.bottom),
      gridPaint,
    );
  }
  for (int i = 0; i <= bounds.cellsHigh; i++) {
    final double y = gridRect.top + (i * gridRect.height / bounds.cellsHigh);
    canvas.drawLine(
      Offset(gridRect.left, y),
      Offset(gridRect.right, y),
      gridPaint,
    );
  }
}

void _drawAxisTicks(
  Canvas canvas,
  Size size,
  _GridBounds bounds, {
  EdgeInsets insets = EdgeInsets.zero,
  double fontSize = 8,
}) {
  final Rect gridRect = _gridRect(size, insets);
  final double tickLen = math.max(3, fontSize * 0.38);
  final Paint tickPaint = Paint()
    ..color = Colors.white54
    ..strokeWidth = 0.9;
  final TextPainter textPainter = TextPainter(
    textDirection: TextDirection.ltr,
    maxLines: 1,
  );

  final int columns = math.min(10, bounds.cellsWide);
  for (int i = 0; i < columns; i++) {
    final double x =
        gridRect.left + ((i + 0.5) * gridRect.width / bounds.cellsWide);
    canvas.drawLine(
      Offset(x, gridRect.top - tickLen),
      Offset(x, gridRect.top),
      tickPaint,
    );
    final String label = String.fromCharCode('A'.codeUnitAt(0) + i);
    textPainter.text = TextSpan(
      text: label,
      style: TextStyle(
        color: Color(0xB3FFFFFF),
        fontSize: fontSize,
        letterSpacing: 0.2,
      ),
    );
    textPainter.layout();
    textPainter.paint(
      canvas,
      Offset(
        x - (textPainter.width / 2),
        gridRect.top - tickLen - textPainter.height,
      ),
    );
  }

  final int rows = math.min(10, bounds.cellsHigh);
  for (int i = 0; i < rows; i++) {
    final double y =
        gridRect.top + ((i + 0.5) * gridRect.height / bounds.cellsHigh);
    canvas.drawLine(
      Offset(gridRect.left - tickLen, y),
      Offset(gridRect.left, y),
      tickPaint,
    );
    final String label = '${i + 1}';
    textPainter.text = TextSpan(
      text: label,
      style: TextStyle(
        color: Color(0xB3FFFFFF),
        fontSize: fontSize,
        letterSpacing: 0.2,
      ),
    );
    textPainter.layout();
    textPainter.paint(
      canvas,
      Offset(
        gridRect.left - textPainter.width - 6,
        y - (textPainter.height / 2),
      ),
    );
  }
}

void _drawSectorNumbers(
  Canvas canvas,
  Size size,
  _GridBounds bounds, {
  EdgeInsets insets = EdgeInsets.zero,
  double fontSize = 16,
}) {
  final Rect gridRect = _gridRect(size, insets);
  final int leftCols = math.max(1, bounds.cellsWide ~/ 2);
  final int topRows = math.max(1, bounds.cellsHigh ~/ 2);
  final double leftWidth = gridRect.width * (leftCols / bounds.cellsWide);
  final double topHeight = gridRect.height * (topRows / bounds.cellsHigh);

  final Rect sector1 = Rect.fromLTWH(
    gridRect.left,
    gridRect.top,
    leftWidth,
    topHeight,
  );
  final Rect sector2 = Rect.fromLTWH(
    gridRect.left + leftWidth,
    gridRect.top,
    gridRect.width - leftWidth,
    topHeight,
  );
  final Rect sector3 = Rect.fromLTWH(
    gridRect.left,
    gridRect.top + topHeight,
    leftWidth,
    gridRect.height - topHeight,
  );
  final Rect sector4 = Rect.fromLTWH(
    gridRect.left + leftWidth,
    gridRect.top + topHeight,
    gridRect.width - leftWidth,
    gridRect.height - topHeight,
  );

  final TextPainter textPainter = TextPainter(
    textDirection: TextDirection.ltr,
    maxLines: 1,
  );
  final TextStyle sectorStyle = TextStyle(
    color: const Color(0x66FFFFFF),
    fontSize: fontSize,
    fontWeight: FontWeight.w700,
    letterSpacing: 0.3,
  );

  void paintSectorLabel(Rect sectorRect, String label) {
    final double pad = math.max(
      3,
      math.max(
        fontSize * 0.2,
        math.min(sectorRect.width, sectorRect.height) * 0.07,
      ),
    );
    textPainter.text = TextSpan(text: label, style: sectorStyle);
    textPainter.layout();

    final Offset topRight = Offset(
      sectorRect.right - textPainter.width - pad,
      sectorRect.top + pad,
    );
    final Offset bottomLeft = Offset(
      sectorRect.left + pad,
      sectorRect.bottom - textPainter.height - pad,
    );
    textPainter.paint(canvas, topRight);
    textPainter.paint(canvas, bottomLeft);
  }

  paintSectorLabel(sector1, '1');
  paintSectorLabel(sector2, '2');
  paintSectorLabel(sector3, '3');
  paintSectorLabel(sector4, '4');
}

void _drawSectorSeparators(
  Canvas canvas,
  Size size,
  _GridBounds bounds, {
  EdgeInsets insets = EdgeInsets.zero,
  Color color = const Color(0x88FFFFFF),
  double strokeWidth = 2.4,
}) {
  final Rect gridRect = _gridRect(size, insets);
  final int leftCols = math.max(1, bounds.cellsWide ~/ 2);
  final int topRows = math.max(1, bounds.cellsHigh ~/ 2);
  final double splitX =
      gridRect.left + (leftCols * gridRect.width / bounds.cellsWide);
  final double splitY =
      gridRect.top + (topRows * gridRect.height / bounds.cellsHigh);
  final Paint paint = Paint()
    ..color = color
    ..strokeWidth = strokeWidth
    ..strokeCap = StrokeCap.round;
  canvas.drawLine(
    Offset(splitX, gridRect.top),
    Offset(splitX, gridRect.bottom),
    paint,
  );
  canvas.drawLine(
    Offset(gridRect.left, splitY),
    Offset(gridRect.right, splitY),
    paint,
  );
}

String _opponentTeamId(String teamId) {
  if (teamId == 'blue') {
    return 'red';
  }
  if (teamId == 'red') {
    return 'blue';
  }
  return _teamColors.keys.firstWhere(
    (String candidate) => candidate != teamId,
    orElse: () => teamId,
  );
}

List<String> _enemyMoveDirectionsSinceSurface({
  required List<TurnEvent> history,
  required String enemyTeamId,
}) {
  if (history.isEmpty) {
    return const <String>[];
  }
  final List<TurnEvent> turns = history.toList(growable: false)
    ..sort((TurnEvent a, TurnEvent b) => a.turnIndex.compareTo(b.turnIndex));
  final List<String> directions = <String>[];
  for (final TurnEvent turn in turns) {
    for (final JsonMap event in turn.outcomeEvents) {
      if (_string(event['team_id']) != enemyTeamId) {
        continue;
      }
      final String type = _string(event['type']);
      if (type != 'move') {
        continue;
      }
      final String direction = _string(event['direction']).toUpperCase();
      if (_directionDelta(direction) != null) {
        directions.add(direction);
      }
    }
  }
  return directions;
}

_GridPoint _bestHypothesisForDirections({
  required List<_GridPoint> hypotheses,
  required List<String> enemyDirections,
  _GridPoint? preferred,
}) {
  if (hypotheses.length == 1) {
    return hypotheses.first;
  }
  final _GridPoint center = _centroid(hypotheses);
  _GridPoint best = hypotheses.first;
  int bestScore = -1 << 20;
  int bestTieDistance = 1 << 30;

  final _GridPoint reference = preferred ?? center;
  for (final _GridPoint candidate in hypotheses) {
    final int score = _directionReplayScore(
      anchor: candidate,
      enemyDirections: enemyDirections,
      maxPoints: 28,
    );
    final int tieDistance = _gridDistanceSquared(candidate, reference);
    if (score > bestScore ||
        (score == bestScore && tieDistance < bestTieDistance)) {
      best = candidate;
      bestScore = score;
      bestTieDistance = tieDistance;
    }
  }
  return best;
}

int _directionReplayScore({
  required _GridPoint anchor,
  required List<String> enemyDirections,
  required int maxPoints,
}) {
  final int maxDirections = math.max(0, maxPoints - 1);
  final int startIndex = math.max(0, enemyDirections.length - maxDirections);
  _GridPoint cursor = anchor;
  int score = 0;
  for (int i = enemyDirections.length - 1; i >= startIndex; i--) {
    cursor = _stepGridPoint(cursor, _oppositeDirection(enemyDirections[i]));
    if (_inBoard(cursor, boardSize: 10)) {
      score += 2;
    } else {
      score -= 3;
    }
  }
  return score;
}

List<_GridPoint> _traceFromEnemyDirections({
  required _GridPoint anchor,
  required List<String> enemyDirections,
  required int maxPoints,
}) {
  final int maxDirections = math.max(0, maxPoints - 1);
  final int startIndex = math.max(0, enemyDirections.length - maxDirections);
  final List<_GridPoint> reversed = <_GridPoint>[anchor];
  _GridPoint cursor = anchor;
  for (int i = enemyDirections.length - 1; i >= startIndex; i--) {
    cursor = _stepGridPoint(cursor, _oppositeDirection(enemyDirections[i]));
    reversed.add(cursor);
  }
  return reversed.reversed.toList(growable: false);
}

_GridPoint _stepGridPoint(_GridPoint start, String direction) {
  final (int dx, int dy)? delta = _directionDelta(direction);
  if (delta == null) {
    return start;
  }
  return _GridPoint(start.x + delta.$1, start.y + delta.$2);
}

(int, int)? _directionDelta(String direction) {
  return switch (direction.toUpperCase()) {
    'N' => (0, -1),
    'S' => (0, 1),
    'E' => (1, 0),
    'W' => (-1, 0),
    _ => null,
  };
}

String _oppositeDirection(String direction) {
  return switch (direction.toUpperCase()) {
    'N' => 'S',
    'S' => 'N',
    'E' => 'W',
    'W' => 'E',
    _ => direction,
  };
}

bool _inBoard(_GridPoint point, {required int boardSize}) {
  return point.x >= 0 &&
      point.y >= 0 &&
      point.x < boardSize &&
      point.y < boardSize;
}

int _gridDistanceSquared(_GridPoint a, _GridPoint b) {
  final int dx = a.x - b.x;
  final int dy = a.y - b.y;
  return (dx * dx) + (dy * dy);
}

_GridPoint _centroid(List<_GridPoint> points) {
  if (points.isEmpty) {
    return const _GridPoint(0, 0);
  }
  double x = 0;
  double y = 0;
  for (final _GridPoint p in points) {
    x += p.x;
    y += p.y;
  }
  return _GridPoint((x / points.length).round(), (y / points.length).round());
}

List<_GridPoint> _orthogonalTrace(List<_GridPoint> trace) {
  if (trace.length < 2) {
    return trace;
  }
  final List<_GridPoint> expanded = <_GridPoint>[trace.first];
  for (int i = 1; i < trace.length; i++) {
    final _GridPoint target = trace[i];
    int x = expanded.last.x;
    int y = expanded.last.y;
    while (x != target.x) {
      x += target.x > x ? 1 : -1;
      expanded.add(_GridPoint(x, y));
    }
    while (y != target.y) {
      y += target.y > y ? 1 : -1;
      expanded.add(_GridPoint(x, y));
    }
  }
  return expanded;
}

_GridPoint? _pointFromDynamic(dynamic raw) {
  final JsonMap map = _map(raw);
  if (map.isEmpty) {
    return null;
  }
  return _GridPoint(_int(map['x']), _int(map['y']));
}

List<_GridPoint> _pointsFromDynamic(dynamic raw) {
  return _list(raw)
      .map((dynamic item) => _pointFromDynamic(item))
      .whereType<_GridPoint>()
      .toList(growable: false);
}

List<_GridPoint>? _nullablePointList(_GridPoint? point) {
  if (point == null) {
    return null;
  }
  return <_GridPoint>[point];
}

Map<String, int> _intMap(dynamic raw) {
  final JsonMap map = _map(raw);
  return <String, int>{
    for (final MapEntry<String, dynamic> entry in map.entries)
      entry.key: _int(entry.value),
  };
}

JsonMap _map(dynamic raw) {
  if (raw is JsonMap) {
    return raw;
  }
  if (raw is Map) {
    return raw.map((dynamic k, dynamic v) => MapEntry(k.toString(), v));
  }
  return <String, dynamic>{};
}

List<dynamic> _list(dynamic raw) {
  if (raw is List<dynamic>) {
    return raw;
  }
  if (raw is List) {
    return raw.toList();
  }
  return const <dynamic>[];
}

List<String> _stringList(dynamic raw) {
  return _list(raw)
      .map((dynamic v) => _string(v))
      .where((String text) => text.isNotEmpty)
      .toList(growable: false);
}

String _string(dynamic raw, {String fallback = ''}) {
  return raw is String ? raw : fallback;
}

int _int(dynamic raw, {int fallback = 0}) {
  if (raw is int) {
    return raw;
  }
  if (raw is num) {
    return raw.toInt();
  }
  if (raw is String) {
    return int.tryParse(raw) ?? fallback;
  }
  return fallback;
}

int? _nullableInt(dynamic raw) {
  if (raw is int) {
    return raw;
  }
  if (raw is num) {
    return raw.toInt();
  }
  if (raw is String) {
    return int.tryParse(raw);
  }
  return null;
}
