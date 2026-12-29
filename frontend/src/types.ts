export interface Channel {
  id: string;
  label: string;
  type: string;
  model: string;
  base_url: string;
  description: string;
  configured: boolean;
  key_env: string;
}

export interface ChannelsResponse {
  channels: Channel[];
  default_channel: string;
  config_path: string;
}

export interface Participant {
  name: string;
  message_count: number;
  first_seen: string | null;
  last_seen: string | null;
  media_count: number;
}

export interface PreviewMessage {
  index: number;
  speaker: string;
  content: string;
  timestamp: string | null;
  message_type: string;
  sticker: string | null;
}

export interface ParseResponse {
  parse_id: string;
  format_detected: string;
  encoding: string;
  total_messages: number;
  sample_size: number;
  sample_threshold: number;
  sample_low: boolean;
  ignored_noise_count: number;
  ignored_noise_examples: { speaker: string; content: string; reason: string }[];
  total_lines: number;
  dropped_lines: number;
  participants: Participant[];
  warnings: string[];
  preview: PreviewMessage[];
}

export interface AttributeItem {
  value: string;
  confidence: number;
  evidence: string[];
  details?: string[];
}

export interface AttributeOrderItem {
  key: string;
  label: string;
}

export interface SharedEvent {
  id?: string;
  title: string;
  summary: string;
  date: string;
  timestamp?: string;
  emotion?: string;
  emotion_score?: number;
  retention?: number;
  importance?: number;
  memory_clarity?: string;
  is_recent?: boolean;
  is_emotional_peak?: boolean;
  participants: string[];
  evidence: string[];
}

export interface MemoryPoint {
  id: string;
  type: string;
  type_label?: string;
  title: string;
  summary: string;
  timestamp: string;
  date: string;
  age_days?: number | null;
  relative_time: string;
  emotion: string;
  emotion_score: number;
  importance: number;
  retention: number;
  memory_clarity: string;
  is_recent: boolean;
  is_emotional_peak: boolean;
  participants: string[];
  evidence: string[];
  week_key?: string;
  month_key?: string;
  day_emotion_level?: string;
  day_remember_level?: string;
  week_importance?: number;
  week_importance_level?: string;
  month_importance?: number;
  month_importance_level?: string;
  first_impression?: string;
  manual?: boolean;
  created_by?: string;
}

export interface RecentRecord {
  id?: string;
  index?: number;
  speaker: string;
  content: string;
  timestamp: string;
  date?: string;
  relative_time?: string;
  message_type?: string;
  emotion?: string;
  emotion_score?: number;
  is_emotional?: boolean;
}

export interface EmotionStats {
  counts: Record<string, number>;
  peak_count: number;
  average_score: number;
  max_score: number;
  recent_emotional_count?: number;
  recent_average_score?: number;
}

export interface MemoryTimelineStats {
  total_points: number;
  emotional_peak_count: number;
  recent_record_count: number;
  recent_memory_count?: number;
  earliest_at?: string | null;
  latest_at?: string | null;
  reference_at?: string | null;
  today?: string;
  average_retention: number;
}

export interface FirstImpression {
  date: string;
  text: string;
  top_event?: MemoryPoint | null;
  emotion_score?: number;
  emotion_grade?: number;
  emotion_level?: string;
  memory_worthiness?: number;
  remember_grade?: number;
  remember_level?: string;
  week_importance?: number;
  week_importance_level?: string;
  month_importance?: number;
  month_importance_level?: string;
  is_recent_three_weeks?: boolean;
}

export interface MemoryDaySummary {
  date: string;
  week_key?: string;
  month_key?: string;
  message_count?: number;
  speaker_message_count?: number;
  emotion_score?: number;
  emotion_grade?: number;
  emotion_level?: string;
  memory_worthiness?: number;
  remember?: boolean;
  remember_grade?: number;
  remember_level?: string;
  top_event?: MemoryPoint | null;
  top_events?: MemoryPoint[];
  first_impression?: string;
  summary?: string;
  is_recent_three_weeks?: boolean;
  week_importance?: number;
  week_importance_level?: string;
  month_importance?: number;
  month_importance_level?: string;
}

export interface MemoryWeekSummary {
  week_key: string;
  start_date: string;
  end_date: string;
  first_date?: string;
  last_date?: string;
  month_keys?: string[];
  days_count: number;
  remembered_days?: number;
  importance: number;
  importance_grade?: number;
  importance_level: string;
  emotion_score?: number;
  emotion_grade?: number;
  emotion_level?: string;
  summary: string;
  top_event?: MemoryPoint | null;
  top_events?: MemoryPoint[];
  first_impressions?: FirstImpression[];
  is_latest_period?: boolean;
  is_previous_period?: boolean;
}

export interface MemoryMonthSummary {
  month_key: string;
  start_date: string;
  end_date: string;
  first_date?: string;
  last_date?: string;
  days_count: number;
  remembered_days?: number;
  importance: number;
  importance_grade?: number;
  importance_level: string;
  emotion_score?: number;
  emotion_grade?: number;
  emotion_level?: string;
  summary: string;
  top_event?: MemoryPoint | null;
  top_events?: MemoryPoint[];
  first_impressions?: FirstImpression[];
  is_latest_period?: boolean;
  is_previous_period?: boolean;
}

export interface MemoryHierarchy {
  reference_date?: string | null;
  recent_three_weeks?: {
    reference_date?: string | null;
    start_date?: string | null;
    end_date?: string | null;
    day_count: number;
    days: FirstImpression[];
  };
  first_impressions: FirstImpression[];
  daily: MemoryDaySummary[];
  weekly: MemoryWeekSummary[];
  monthly: MemoryMonthSummary[];
}

export interface Memories {
  summary: string;
  shared_events: SharedEvent[];
  facts_about_speaker: string[];
  facts_about_other: string[];
  preferences: string[];
  promises: string[];
  running_jokes: string[];
  timeline?: MemoryPoint[];
  emotional_peaks?: MemoryPoint[];
  recent_records?: RecentRecord[];
  emotion_stats?: EmotionStats;
  stats?: MemoryTimelineStats;
  hierarchy?: MemoryHierarchy;
  daily_summaries?: MemoryDaySummary[];
  weekly_summaries?: MemoryWeekSummary[];
  monthly_summaries?: MemoryMonthSummary[];
  first_impressions?: FirstImpression[];
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  silent?: boolean;
  emotion?: string;
  emotion_intensity?: number;
  emotion_reason?: string;
}

export interface EmotionState {
  mode: boolean;
  emotion: string;
  intensity: number;
  scores?: Record<string, number>;
  stability?: number;
  emotion_delta?: number;
  special_event?: boolean;
  previous_emotion?: string;
  cause: string;
  similar_causes: string[];
  matched_via?: string;
  triggered_at?: string;
  updated_at?: string;
  duration_minutes?: number;
  unresolved_turns?: number;
  ignored_turns?: number;
  did_reply: boolean;
  next_behavior: string;
  reply_hint?: string;
  reply_length_hint?: string;
  response_style?: string;
  recovery_condition?: string;
  silence_probability?: number;
  source?: string;
}

export interface ChatResponse {
  session_id: string;
  speaker: string;
  display_name: string;
  channel_id: string;
  channel_label: string;
  model: string;
  reply: string;
  history: ChatMessage[];
  memories_used: string[];
  emotion_mode: boolean;
  emotion_state: EmotionState;
  emotion_intensity: number;
  emotion_reason: string;
  did_reply: boolean;
  next_behavior: string;
  ignored_input?: boolean;
  ignored_reason?: string;
}

export interface CountedText {
  text: string;
  count?: number | null;
}

export interface EmojiUsage {
  rate: number;
  favorites: CountedText[];
  summary: string;
}

export interface StickerHabit {
  rate: number;
  count: number;
  favorites: CountedText[];
  triggers: string[];
  summary: string;
}

export interface SpeechStyle {
  summary: string;
  tone_tags: string[];
  catchphrases: CountedText[];
  sentence_patterns: string[];
  punctuation_habits: string[];
  laughing_style: string[];
  vocabulary: string[];
  example_quotes: string[];
  emoji_usage: EmojiUsage;
  sticker_habit: StickerHabit;
}

export interface ProfileStats {
  total_messages: number;
  text_messages: number;
  media_messages: number;
  share_of_chat: number;
  total_chars: number;
  avg_chars: number;
  median_chars: number;
  max_chars: number;
  active_days: number;
  first_seen: string | null;
  last_seen: string | null;
  hourly_activity: number[];
  weekday_activity: number[];
  peak_hours: string[];
  night_ratio: number;
  top_period: string;
}

export interface PersonaContourPoint {
  key: string;
  label: string;
  value: string;
  confidence: number;
  score: number;
  details: string[];
  evidence: string[];
  editable: boolean;
}

export interface JungianFunction {
  key: string;
  label: string;
  score: number;
  rank?: number;
  confidence: number;
  summary: string;
  evidence: string[];
  editable?: boolean;
}

export interface JungianEvaluation {
  value: string;
  summary: string;
  type_tendency?: string;
  stack?: string[];
  top_functions?: string[];
  confidence?: number;
  differentiation?: number;
  source?: string;
  reference_note?: string;
  manual_edited?: boolean;
}

export interface PsychologyDimension {
  value: string;
  confidence: number;
  details: string[];
  evidence: string[];
  functions?: JungianFunction[];
  scores?: Record<string, number>;
  evaluation?: JungianEvaluation;
}

export interface PsychologyProfile {
  summary: string;
  dimensions: Record<string, PsychologyDimension>;
  jungian_functions: JungianFunction[];
  jungian_evaluation?: JungianEvaluation;
  roleplay_rules: string[];
  disclaimer?: string;
  source?: string;
}

export interface PsychologyContourPoint extends PersonaContourPoint {
  functions?: JungianFunction[];
}

export interface TimeContext {
  today: string;
  today_time?: string;
  weekday?: string;
  chat_first_at?: string | null;
  chat_last_at?: string | null;
  days_since_chat?: number | null;
}

export interface DailyProfileUpdate {
  key: string;
  label: string;
  value: string;
  confidence: number;
  reason?: string;
}

export interface DailyHighlight {
  id?: string;
  type?: string;
  type_label?: string;
  title?: string;
  summary?: string;
  timestamp?: string;
  emotion?: string;
  emotion_score?: number;
  importance?: number;
}

export interface DailyReaction {
  text: string;
  source: string;
  as_of: string;
  memory_cutoff?: string;
  included_days?: string[];
  uses_future_confirmed?: boolean;
  future_leak_guard?: boolean;
}

export interface DailyDistillationDay {
  date: string;
  has_timestamp: boolean;
  message_count: number;
  speaker_message_count: number;
  remember: boolean;
  memory_worthiness: number;
  memory_reason: string;
  has_valid_profile_info: boolean;
  valid_profile_dimensions: { key: string; label: string; value: string; confidence: number }[];
  profile_updates: DailyProfileUpdate[];
  highlights: DailyHighlight[];
  emotion_events?: EmotionEvent[];
  emotion_triggers_learned?: EmotionTrigger[];
  emotion_peak: number;
  emotion_score?: number;
  emotion_grade?: number;
  emotion_level?: string;
  remember_grade?: number;
  remember_level?: string;
  week_key?: string;
  week_importance?: number;
  week_importance_level?: string;
  month_key?: string;
  month_importance?: number;
  month_importance_level?: string;
  first_impression?: string;
  reaction: DailyReaction;
  future_leak_guard: boolean;
  memory_cutoff?: string;
}

export interface OverallRescan {
  generated_at: string;
  source: string;
  days_scanned: number;
  remembered_days: number;
  memories_after_rescan: number;
  emotional_peaks_after_rescan: number;
  updated_dimensions: string[];
  note: string;
}

export interface DailyDistillation {
  today: string;
  timezone?: string;
  time_context?: TimeContext;
  total_days: number;
  remembered_days: number;
  days: DailyDistillationDay[];
  overall_rescan?: OverallRescan;
}

export interface PersonProfile {
  speaker: string;
  display_name: string;
  overview: string;
  confidence: number;
  confidence_factors?: ConfidenceFactors;
  attributes: Record<string, AttributeItem>;
  attribute_order: AttributeOrderItem[];
  speech_style: SpeechStyle;
  stats: ProfileStats;
  memories?: Memories;
  contour?: PersonaContourPoint[];
  psychology?: PsychologyProfile;
  emotion_profile?: EmotionProfile;
  psychology_contour?: PsychologyContourPoint[];
  time_context?: TimeContext;
  daily?: DailyDistillation;
  system_prompt: string;
  source: string;
  ai_channel?: string;
  ai_model?: string;
  fallback_reason?: string;
}

export interface AnalysisMeta {
  total_messages: number;
  sample_size: number;
  sample_threshold: number;
  sample_low: boolean;
  sample_warning?: string;
  ignored_noise_count: number;
  ignored_noise_examples?: { speaker: string; content: string; reason: string }[];
  speakers_requested: string[];
  channel_id: string;
  channel_label: string;
  channel_type: string;
  channel_configured: boolean;
  ai_used: boolean;
  ai_success_count: number;
  warnings: string[];
  generated_at: string;
}

export interface ConfidenceFactors {
  raw_score: number;
  adjusted_score: number;
  sample_size: number;
  chat_sample_size: number;
  effective_sample: number;
  sample_threshold: number;
  sample_low: boolean;
  sample_factor: number;
  quality_factor: number;
  noise_ratio: number;
  ignored_noise_count: number;
  supported_attributes: number;
  explanation: string;
}

export interface EmotionDimension {
  key: string;
  label: string;
  description?: string;
  summary: string;
  expression?: string;
  triggers: string[];
  similar_causes: string[];
  intensity: number;
  silence_probability: number;
  recovery?: string;
  response_style?: string;
}

export interface EmotionTrigger {
  emotion: string;
  cause: string;
  similar_causes: string[];
  keywords?: string[];
  response_style?: string;
  silence_probability?: number;
  recovery?: string;
  intensity?: number;
  count?: number;
  evidence?: string[];
  trigger_texts?: string[];
}

export interface EmotionEvent {
  date?: string;
  timestamp?: string;
  emotion: string;
  raw_emotion?: string;
  intensity: number;
  cause: string;
  similar_causes: string[];
  response_style?: string;
  recovery?: string;
  expression?: string;
  trigger_text?: string;
}

export interface EmotionProfile {
  enabled: boolean;
  summary: string;
  baseline?: string;
  dimensions: Record<string, EmotionDimension>;
  triggers: EmotionTrigger[];
  events?: EmotionEvent[];
  rules: string[];
  confidence?: number;
  source?: string;
}

export interface AnalyzeResponse {
  analysis_id: string;
  profiles: PersonProfile[];
  meta: AnalysisMeta;
}

export interface ProfileUpdateResponse {
  profile: PersonProfile;
  contour: PersonaContourPoint[];
  psychology: PsychologyProfile;
  psychology_contour: PsychologyContourPoint[];
  system_prompt: string;
  updated_dimensions: string[];
  updated_psychology: string[];
  updated_memories: string[];
  deleted_memories: string[];
}

export interface SampleResponse {
  filename: string;
  content: string;
}

export type ExportFormat = "md" | "json" | "yaml";

