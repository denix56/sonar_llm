typedef JsonMap = Map<String, dynamic>;

class SpectatorSnapshot {
  SpectatorSnapshot({
    required this.status,
    required this.matchId,
    required this.turnIndex,
    required this.activeTeamId,
    required this.winner,
    required this.terminalReason,
    required this.maxTurns,
    required this.boardState,
    required this.cards,
    required this.history,
    required this.lastTurn,
    required this.mode,
    required this.runProfile,
    required this.jobType,
    required this.trainingState,
  });

  final String status;
  final int? matchId;
  final int turnIndex;
  final String activeTeamId;
  final String? winner;
  final String? terminalReason;
  final int maxTurns;
  final JsonMap boardState;
  final Map<String, Map<String, RoleCardSnapshot>> cards;
  final List<TurnEvent> history;
  final TurnEvent? lastTurn;
  final String mode;
  final String runProfile;
  final String jobType;
  final TrainingStateSnapshot trainingState;

  factory SpectatorSnapshot.fromJson(JsonMap json) {
    final JsonMap rawCards = _map(json['cards']);
    final Map<String, Map<String, RoleCardSnapshot>> cardsByTeam = {};
    for (final MapEntry<String, dynamic> teamEntry in rawCards.entries) {
      final JsonMap teamCards = _map(teamEntry.value);
      cardsByTeam[teamEntry.key] = {
        for (final MapEntry<String, dynamic> roleEntry in teamCards.entries)
          roleEntry.key: RoleCardSnapshot.fromJson(_map(roleEntry.value)),
      };
    }

    final List<TurnEvent> history = _list(json['history'])
        .map((dynamic event) => TurnEvent.fromJson(_map(event)))
        .toList(growable: false);

    final JsonMap rawLastTurn = _mapOrEmpty(json['last_turn']);
    return SpectatorSnapshot(
      status: _string(json['status'], fallback: 'idle'),
      matchId: _nullableInt(json['match_id']),
      turnIndex: _int(json['turn_index']),
      activeTeamId: _string(json['active_team_id'], fallback: 'blue'),
      winner: _nullableString(json['winner']),
      terminalReason: _nullableString(json['terminal_reason']),
      maxTurns: _int(json['max_turns']),
      boardState: _map(json['board_state']),
      cards: cardsByTeam,
      history: history,
      lastTurn: rawLastTurn.isEmpty ? null : TurnEvent.fromJson(rawLastTurn),
      mode: _string(json['mode'], fallback: 'no_rl'),
      runProfile: _string(json['run_profile'], fallback: 'mirror_self_play'),
      jobType: _string(json['job_type'], fallback: 'none'),
      trainingState: TrainingStateSnapshot.fromJson(
        _map(json['training_state']),
      ),
    );
  }

  List<CommunicationLine> communicationLines({int limit = 80}) {
    final List<CommunicationLine> lines = [];
    for (final TurnEvent turnEvent in history) {
      for (final ProposalEvent proposal in turnEvent.proposals) {
        for (final OutgoingMessage message in proposal.outgoingMessages) {
          lines.add(
            CommunicationLine(
              turnIndex: turnEvent.turnIndex,
              teamId: turnEvent.teamId,
              fromRole: proposal.role,
              toRole: message.toRole,
              kind: message.kind,
              content: message.content,
            ),
          );
        }
      }
      for (final JsonMap event in turnEvent.outcomeEvents) {
        final String type = _string(event['type']);
        if (type == 'move') {
          final String direction = _string(event['direction']).toUpperCase();
          if (direction.isNotEmpty) {
            lines.add(
              CommunicationLine(
                turnIndex: turnEvent.turnIndex,
                teamId: turnEvent.teamId,
                fromRole: 'captain',
                toRole: 'all',
                kind: 'order_move',
                content: 'Move $direction.',
              ),
            );
          }
          continue;
        }
        if (type == 'surface') {
          final int? sector = _nullableInt(event['sector']);
          lines.add(
            CommunicationLine(
              turnIndex: turnEvent.turnIndex,
              teamId: turnEvent.teamId,
              fromRole: 'captain',
              toRole: 'all',
              kind: 'order_surface',
              content: sector == null
                  ? 'Surface.'
                  : 'Surface in sector $sector.',
            ),
          );
          continue;
        }
        if (type == 'torpedo') {
          final String target = _pointLabel(event['target']);
          lines.add(
            CommunicationLine(
              turnIndex: turnEvent.turnIndex,
              teamId: turnEvent.teamId,
              fromRole: 'captain',
              toRole: 'all',
              kind: 'order_torpedo',
              content: target.isEmpty
                  ? 'Launch torpedo.'
                  : 'Launch torpedo at $target.',
            ),
          );
          continue;
        }
        if (type == 'mine_placed') {
          final String target = _pointLabel(event['position']);
          lines.add(
            CommunicationLine(
              turnIndex: turnEvent.turnIndex,
              teamId: turnEvent.teamId,
              fromRole: 'captain',
              toRole: 'all',
              kind: 'order_mine_deploy',
              content: target.isEmpty
                  ? 'Deploy mine.'
                  : 'Deploy mine at $target.',
            ),
          );
          continue;
        }
        if (type == 'mine_triggered') {
          final String target = _pointLabel(event['target']);
          lines.add(
            CommunicationLine(
              turnIndex: turnEvent.turnIndex,
              teamId: turnEvent.teamId,
              fromRole: 'captain',
              toRole: 'all',
              kind: 'order_mine_activate',
              content: target.isEmpty
                  ? 'Activate mine.'
                  : 'Activate mine at $target.',
            ),
          );
          continue;
        }
        if (type == 'silence') {
          final String direction = _string(event['direction']).toUpperCase();
          final int? distance = _nullableInt(event['distance']);
          final String phrase = direction.isEmpty
              ? 'Silence mode'
              : 'Silence mode $direction';
          lines.add(
            CommunicationLine(
              turnIndex: turnEvent.turnIndex,
              teamId: turnEvent.teamId,
              fromRole: 'captain',
              toRole: 'all',
              kind: 'order_silence',
              content: distance == null ? '$phrase.' : '$phrase x$distance.',
            ),
          );
          continue;
        }
      }
    }
    lines.sort(
      (CommunicationLine a, CommunicationLine b) =>
          b.turnIndex.compareTo(a.turnIndex),
    );
    if (lines.length <= limit) {
      return lines;
    }
    return lines.sublist(0, limit);
  }
}

class RoleCardSnapshot {
  RoleCardSnapshot({
    required this.teamId,
    required this.role,
    required this.cardTemplate,
    required this.turn,
    required this.visibleState,
    required this.messageInbox,
    required this.legalHints,
  });

  final String teamId;
  final String role;
  final String cardTemplate;
  final int turn;
  final JsonMap visibleState;
  final List<IncomingMessage> messageInbox;
  final JsonMap legalHints;

  factory RoleCardSnapshot.fromJson(JsonMap json) {
    return RoleCardSnapshot(
      teamId: _string(json['team_id']),
      role: _string(json['role']),
      cardTemplate: _string(json['card_template']),
      turn: _int(json['turn']),
      visibleState: _map(json['visible_state']),
      messageInbox: _list(json['message_inbox'])
          .map((dynamic m) => IncomingMessage.fromJson(_map(m)))
          .toList(growable: false),
      legalHints: _map(json['legal_hints']),
    );
  }
}

class IncomingMessage {
  IncomingMessage({
    required this.fromRole,
    required this.toRole,
    required this.kind,
    required this.content,
  });

  final String fromRole;
  final String toRole;
  final String kind;
  final String content;

  factory IncomingMessage.fromJson(JsonMap json) {
    return IncomingMessage(
      fromRole: _string(json['from_role'], fallback: 'unknown'),
      toRole: _string(json['to_role'], fallback: 'unknown'),
      kind: _string(json['kind'], fallback: 'note'),
      content: _string(json['content']),
    );
  }
}

class TurnEvent {
  TurnEvent({
    required this.turnIndex,
    required this.teamId,
    required this.proposals,
    required this.outcomeEvents,
    required this.winner,
  });

  final int turnIndex;
  final String teamId;
  final List<ProposalEvent> proposals;
  final List<JsonMap> outcomeEvents;
  final String? winner;

  factory TurnEvent.fromJson(JsonMap json) {
    return TurnEvent(
      turnIndex: _int(json['turn_index']),
      teamId: _string(json['team_id'], fallback: 'unknown'),
      proposals: _list(json['proposals'])
          .map((dynamic p) => ProposalEvent.fromJson(_map(p)))
          .toList(growable: false),
      outcomeEvents: _list(
        json['outcome_events'],
      ).map((dynamic e) => _map(e)).toList(growable: false),
      winner: _nullableString(json['winner']),
    );
  }
}

class ProposalEvent {
  ProposalEvent({required this.role, required this.outgoingMessages});

  final String role;
  final List<OutgoingMessage> outgoingMessages;

  factory ProposalEvent.fromJson(JsonMap json) {
    return ProposalEvent(
      role: _string(json['role'], fallback: 'unknown'),
      outgoingMessages: _list(json['outgoing_messages'])
          .map((dynamic message) => OutgoingMessage.fromJson(_map(message)))
          .toList(growable: false),
    );
  }
}

class OutgoingMessage {
  OutgoingMessage({
    required this.toRole,
    required this.kind,
    required this.content,
  });

  final String toRole;
  final String kind;
  final String content;

  factory OutgoingMessage.fromJson(JsonMap json) {
    return OutgoingMessage(
      toRole: _string(json['to_role'], fallback: 'unknown'),
      kind: _string(json['kind'], fallback: 'note'),
      content: _string(json['content']),
    );
  }
}

class CommunicationLine {
  CommunicationLine({
    required this.turnIndex,
    required this.teamId,
    required this.fromRole,
    required this.toRole,
    required this.kind,
    required this.content,
  });

  final int turnIndex;
  final String teamId;
  final String fromRole;
  final String toRole;
  final String kind;
  final String content;
}

class ControlResult {
  ControlResult({
    required this.started,
    required this.stopRequested,
    required this.reason,
    required this.matchId,
    required this.mode,
    required this.runProfile,
    required this.jobType,
  });

  final bool started;
  final bool stopRequested;
  final String reason;
  final int? matchId;
  final String mode;
  final String runProfile;
  final String jobType;

  factory ControlResult.fromJson(JsonMap json) {
    return ControlResult(
      started: json['started'] == true,
      stopRequested: json['stop_requested'] == true,
      reason: _string(json['reason']),
      matchId: _nullableInt(json['match_id']),
      mode: _string(json['mode'], fallback: 'no_rl'),
      runProfile: _string(json['run_profile'], fallback: 'mirror_self_play'),
      jobType: _string(json['job_type'], fallback: 'none'),
    );
  }
}

class TrainingStateSnapshot {
  TrainingStateSnapshot({
    required this.status,
    required this.step,
    required this.maxSteps,
    required this.stage,
    required this.stageStep,
    required this.stageMaxSteps,
    required this.stageMessage,
    required this.episodesCollected,
    required this.loss,
    required this.bestWinRate,
    required this.episodeWinners,
    required this.artifactPath,
    required this.error,
  });

  final String status;
  final int step;
  final int maxSteps;
  final String stage;
  final int stageStep;
  final int stageMaxSteps;
  final String? stageMessage;
  final int episodesCollected;
  final double? loss;
  final double? bestWinRate;
  final List<String> episodeWinners;
  final String? artifactPath;
  final String? error;

  factory TrainingStateSnapshot.fromJson(JsonMap json) {
    return TrainingStateSnapshot(
      status: _string(json['status'], fallback: 'idle'),
      step: _int(json['step']),
      maxSteps: _int(json['max_steps']),
      stage: _string(json['stage'], fallback: 'idle'),
      stageStep: _int(json['stage_step']),
      stageMaxSteps: _int(json['stage_max_steps']),
      stageMessage: _nullableString(json['stage_message']),
      episodesCollected: _int(json['episodes_collected']),
      loss: _nullableDouble(json['loss']),
      bestWinRate: _nullableDouble(json['best_win_rate']),
      episodeWinners: _list(json['episode_winners'])
          .map((dynamic raw) => _string(raw))
          .where((String code) => code.isNotEmpty)
          .toList(growable: false),
      artifactPath: _nullableString(json['artifact_path']),
      error: _nullableString(json['error']),
    );
  }
}

String _string(Object? raw, {String fallback = ''}) {
  if (raw is String) {
    return raw;
  }
  return fallback;
}

String? _nullableString(Object? raw) {
  if (raw is String) {
    return raw;
  }
  return null;
}

int _int(Object? raw, {int fallback = 0}) {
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

int? _nullableInt(Object? raw) {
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

double? _nullableDouble(Object? raw) {
  if (raw is double) {
    return raw;
  }
  if (raw is num) {
    return raw.toDouble();
  }
  if (raw is String) {
    return double.tryParse(raw);
  }
  return null;
}

JsonMap _map(Object? raw) {
  if (raw is JsonMap) {
    return raw;
  }
  if (raw is Map) {
    return raw.map(
      (dynamic key, dynamic value) => MapEntry(key.toString(), value),
    );
  }
  return <String, dynamic>{};
}

JsonMap _mapOrEmpty(Object? raw) {
  if (raw is Map) {
    return _map(raw);
  }
  return <String, dynamic>{};
}

List<dynamic> _list(Object? raw) {
  if (raw is List<dynamic>) {
    return raw;
  }
  if (raw is List) {
    return raw.toList();
  }
  return const <dynamic>[];
}

String _pointLabel(Object? raw) {
  final JsonMap point = _map(raw);
  final int? x = _nullableInt(point['x']);
  final int? y = _nullableInt(point['y']);
  if (x == null || y == null) {
    return '';
  }
  return '($x,$y)';
}
