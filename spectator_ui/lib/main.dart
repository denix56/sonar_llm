import 'package:flutter/material.dart';

import 'src/ui/spectator_screen.dart';

const String _defaultApiUrl = 'http://127.0.0.1:8787';
const String _apiBaseUrl = String.fromEnvironment(
  'API_BASE_URL',
  defaultValue: _defaultApiUrl,
);

void main() {
  runApp(const SpectatorApp());
}

class SpectatorApp extends StatelessWidget {
  const SpectatorApp({super.key});

  @override
  Widget build(BuildContext context) {
    final ColorScheme colorScheme = ColorScheme.fromSeed(
      seedColor: const Color(0xFF42C9FF),
      brightness: Brightness.dark,
    );
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Captain Sonar Spectator',
      theme: ThemeData(
        colorScheme: colorScheme,
        brightness: Brightness.dark,
        useMaterial3: true,
        fontFamily: 'Trebuchet MS',
        textTheme: const TextTheme(
          headlineSmall: TextStyle(
            fontFamily: 'Courier New',
            fontWeight: FontWeight.w700,
            letterSpacing: 1.2,
          ),
          titleLarge: TextStyle(
            fontFamily: 'Courier New',
            fontWeight: FontWeight.w700,
            letterSpacing: 0.9,
          ),
          titleMedium: TextStyle(
            fontFamily: 'Courier New',
            fontWeight: FontWeight.w600,
            letterSpacing: 0.7,
          ),
        ),
      ),
      home: const SpectatorScreen(apiBaseUrl: _apiBaseUrl),
    );
  }
}
