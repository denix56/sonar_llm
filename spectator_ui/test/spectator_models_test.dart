import 'package:flutter_test/flutter_test.dart';
import 'package:spectator_ui/src/data/spectator_models.dart';

void main() {
  test('communicationLines announces captain tactical orders', () {
    final SpectatorSnapshot snapshot = SpectatorSnapshot.fromJson(
      <String, dynamic>{
        'status': 'running',
        'match_id': 7,
        'turn_index': 12,
        'active_team_id': 'blue',
        'winner': null,
        'terminal_reason': null,
        'max_turns': 120,
        'board_state': <String, dynamic>{},
        'cards': <String, dynamic>{},
        'history': <dynamic>[
          <String, dynamic>{
            'turn_index': 12,
            'team_id': 'blue',
            'proposals': <dynamic>[],
            'outcome_events': <dynamic>[
              <String, dynamic>{
                'type': 'torpedo',
                'team_id': 'blue',
                'target': <String, dynamic>{'x': 5, 'y': 3},
              },
              <String, dynamic>{
                'type': 'mine_placed',
                'team_id': 'blue',
                'position': <String, dynamic>{'x': 4, 'y': 2},
              },
              <String, dynamic>{
                'type': 'mine_triggered',
                'owner_team_id': 'blue',
                'target': <String, dynamic>{'x': 4, 'y': 2},
              },
              <String, dynamic>{
                'type': 'surface',
                'team_id': 'blue',
                'sector': 2,
              },
              <String, dynamic>{
                'type': 'silence',
                'team_id': 'blue',
                'direction': 'E',
                'distance': 2,
              },
            ],
            'winner': null,
          },
        ],
        'last_turn': <String, dynamic>{},
      },
    );

    final List<CommunicationLine> lines = snapshot.communicationLines(
      limit: 20,
    );

    final Map<String, CommunicationLine> byKind = <String, CommunicationLine>{
      for (final CommunicationLine line in lines) line.kind: line,
    };

    expect(byKind['order_torpedo']?.content, 'Launch torpedo at (5,3).');
    expect(byKind['order_mine_deploy']?.content, 'Deploy mine at (4,2).');
    expect(byKind['order_mine_activate']?.content, 'Activate mine at (4,2).');
    expect(byKind['order_surface']?.content, 'Surface in sector 2.');
    expect(byKind['order_silence']?.content, 'Silence mode E x2.');
    expect(byKind['order_torpedo']?.fromRole, 'captain');
    expect(byKind['order_torpedo']?.toRole, 'all');
  });
}
