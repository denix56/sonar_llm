import 'dart:convert';

import 'package:http/http.dart' as http;

import 'spectator_models.dart';

class SpectatorApi {
  SpectatorApi({required this.baseUrl, http.Client? client}) : _client = client ?? http.Client();

  final String baseUrl;
  final http.Client _client;

  Future<SpectatorSnapshot> fetchSnapshot() async {
    final http.Response response = await _client.get(_uri('/api/spectator/state'));
    final JsonMap json = _decodeJson(response);
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw ApiException(
        'Snapshot request failed (${response.statusCode}): ${json['error'] ?? response.body}',
      );
    }
    return SpectatorSnapshot.fromJson(json);
  }

  Future<ControlResult> startExperiment({String? mode, String? runProfile}) =>
      _controlPost('/api/experiment/start', body: _controlBody(mode: mode, runProfile: runProfile));

  Future<ControlResult> stopExperiment() => _controlPost('/api/experiment/stop');

  Future<ControlResult> restartExperiment({String? mode, String? runProfile}) =>
      _controlPost('/api/experiment/restart', body: _controlBody(mode: mode, runProfile: runProfile));

  Future<ControlResult> _controlPost(
    String path, {
    Map<String, dynamic>? body,
  }) async {
    final http.Response response = await _client.post(
      _uri(path),
      headers: body == null ? null : <String, String>{'content-type': 'application/json'},
      body: body == null ? null : jsonEncode(body),
    );
    final JsonMap json = _decodeJson(response);
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw ApiException(
        'Control request failed (${response.statusCode}): ${json['error'] ?? response.body}',
      );
    }
    return ControlResult.fromJson(json);
  }

  Uri _uri(String path) {
    final Uri base = Uri.parse(baseUrl);
    return base.resolve(path);
  }

  Map<String, dynamic>? _controlBody({String? mode, String? runProfile}) {
    final Map<String, dynamic> body = <String, dynamic>{};
    if (mode != null && mode.isNotEmpty) {
      body['mode'] = mode;
    }
    if (runProfile != null && runProfile.isNotEmpty) {
      body['run_profile'] = runProfile;
    }
    if (body.isEmpty) {
      return null;
    }
    return body;
  }

  JsonMap _decodeJson(http.Response response) {
    final Object? parsed = jsonDecode(response.body);
    if (parsed is Map<String, dynamic>) {
      return parsed;
    }
    if (parsed is Map) {
      return parsed.map((dynamic k, dynamic v) => MapEntry(k.toString(), v));
    }
    throw ApiException('Unexpected JSON payload from server.');
  }

  void dispose() {
    _client.close();
  }
}

class ApiException implements Exception {
  ApiException(this.message);

  final String message;

  @override
  String toString() => message;
}
