export interface TranscriptEntry {
  id: string
  role: 'user' | 'assistant'
  content: string
  createdAt: string
}

/** One persisted chat message as returned by the backend history endpoints. */
export interface ChatMessageRecord {
  message_id: string
  session_id: string
  offre_id?: string | null
  channel: 'advisory' | 'operational'
  role: 'user' | 'assistant'
  content: string
  created_at: string
}

export interface AuthUser {
  user_id: string
  email: string
  full_name?: string | null
  company_name: string
  enterprise_id: string
}

export interface AuthResponse {
  access_token: string
  token_type: string
  user: AuthUser
}

export interface DialogueMessageRequest {
  session_id: string
  message?: string
  offre_id?: string
  form_payload?: Record<string, unknown>
}

export interface AdvisoryMessageRequest {
  session_id: string
  message: string
}

export interface ResetRequest {
  session_id: string
  offre_id?: string
}

export interface DialogueStateSlot {
  value?: string | string[] | null
}

export interface EntityValue {
  valeur: string
  score?: number
  start?: number
  end?: number
}

export interface BassShadowContribution {
  variable: string
  level: 'LOW' | 'MEDIUM' | 'HIGH'
  expert_parameter: number
  centered_parameter: number
  logit_contribution: number
  leave_one_out_probability_delta: number
}

export interface BassShadowResult {
  status: string
  shadow_mode: boolean
  ranking_affected: boolean
  feature_vector?: {
    observed_count?: number
    applicable_count?: number
    unknown_variables?: string[]
    not_applicable_variables?: string[]
    metadata?: Record<string, unknown>
  }
  inference?: {
    model_version?: string
    expert_fit_probability?: number
    calibrated?: boolean
    partnership_model?: string
    marginalized_variables?: string[]
    contributions?: BassShadowContribution[]
    warnings?: string[]
    target_semantics?: string
    metadata?: {
      partnership_model_label?: string
      partnership_model_rationale?: string
      partnership_parameter_source?: string
      [key: string]: unknown
    }
  }
}

export interface MatchingCandidate {
  profil_id: string
  org?: string
  rrf_score?: number
  rang_c1?: number
  rang_c2?: number
  rang_c4?: number
  passed_c3?: boolean
  score_c1_cosinus?: number
  score_c2_bm25?: number
  score_c4?: number
  contributions?: Record<string, number>
  priority_matches?: string[]
  c4_explanation?: {
    graph_support?: number
    priority_matches?: string[]
  }
  raison_c3?: string
  bass_shadow?: BassShadowResult
  [key: string]: unknown
}

export interface MatchingResult {
  offre_id: string
  top_N: MatchingCandidate[]
  nb_candidats_c1?: number
  nb_candidats_c2?: number
  nb_apres_filtres_c3?: number
  nb_final?: number
  metadata?: Record<string, unknown>
}

export interface DocgenResult {
  offre_id?: string
  doc_type?: string
  document?: string
  clauses_used?: number
  metadata?: Record<string, unknown>
  [key: string]: unknown
}

export interface DocumentPdfRequest {
  doc_type: string
  document: string
  metadata?: Record<string, unknown>
  context?: Record<string, unknown>
}

export interface DialogueMessageResponse {
  session_id: string
  offre_id: string
  reply: string
  state: string
  champs_manquants: string[]
  offre_json?: {
    offre_id?: string
    dialogue_state?: Record<string, DialogueStateSlot>
    description_brute?: string
    priority_status?: Record<string, Record<string, boolean>>
    [key: string]: unknown
  } | null
  matching_payload?: Record<string, unknown> | null
  docgen_context?: Record<string, unknown> | null
  alerts?: string[]
  suggested_actions?: string[]
  review_summary?: string | null
  llm_diagnostics?: Record<string, unknown> | null
  validation_nli?: Record<string, unknown> | null
  signaux_contractuels?: Record<string, unknown>
  should_call_ner?: boolean
  should_call_matching?: boolean
  should_propose_nda?: boolean
  should_call_docgen?: boolean
  matching_result?: MatchingResult | null
  docgen_result?: DocgenResult | null
}

export interface AdvisorySource {
  title: string
  excerpt: string
  source: string
  topic: string
}

export interface AdvisoryMessageResponse {
  session_id: string
  reply: string
  mode: string
  source_mode?: string | null
  retrieval_confidence?: number | null
  sources: AdvisorySource[]
  recommended_next_step?: string | null
  llm_diagnostics?: Record<string, unknown> | null
}

export interface HealthResponse {
  status: string
  model: string
}

export interface LoginRequest {
  email: string
  password: string
}

export interface RegisterRequest extends LoginRequest {
  company_name: string
  legal_form: string
  country: string
  city_region: string
  primary_sector: string
  representative_name: string
  short_activity_description?: string
  full_name?: string
}

export interface ProfileCompleteness {
  score: number
  level: 'complete' | 'partial' | 'incomplete'
  filled: string[]
  missing: string[]
}

export interface EnterpriseRelationship {
  relationship_id: string
  source_enterprise_id: string
  target_enterprise_id: string
  relationship_type: string
  status?: string | null
  edge_source?: string | null
  edge_confidence?: number | null
  metadata: Record<string, unknown>
}

export interface EnterprisePublishedOffer {
  offre_id: string
  title: string
  summary: string
  status: string
  publication_status: string
  published_at?: string | null
  submission_deadline?: string | null
  target_zone?: string | null
  partner_type?: string | null
  updated_at: string
}

export interface EnterpriseProfile {
  enterprise_id: string
  profile_uuid?: string | null
  role?: string | null
  display_name?: string | null
  legal_form?: string | null
  sector?: string | null
  location?: string | null
  country?: string | null
  region?: string | null
  registration_number?: string | null
  representative_name?: string | null
  website?: string | null
  email_contact?: string | null
  phone?: string | null
  activity_description?: string | null
  year_founded?: number | null
  size_category?: string | null
  employee_count?: number | null
  annual_revenue_text?: string | null
  annual_revenue_amount?: number | null
  certifications: string[]
  nace_codes: string[]
  zones: string[]
  partnership_types: string[]
  user_keywords: string[]
  derived_keywords: string[]
  notes?: string | null
  created_at: string
  updated_at: string
  is_owner: boolean
  completeness: ProfileCompleteness
  relationships: EnterpriseRelationship[]
  published_offers: EnterprisePublishedOffer[]
}

export interface EnterpriseDirectoryItem {
  enterprise_id: string
  profile_uuid?: string | null
  display_name?: string | null
  sector?: string | null
  country?: string | null
  region?: string | null
  legal_form?: string | null
  size_category?: string | null
  partnership_types: string[]
  certifications: string[]
  zones: string[]
  role?: string | null
  completeness_score: number
  updated_at?: string | null
}

export interface DirectoryResult {
  items: EnterpriseDirectoryItem[]
  total: number
  limit: number
  offset: number
}

export interface DirectorySearchParams {
  q?: string
  sector?: string
  zone?: string
  country?: string
  partnership_type?: string
  limit?: number
  offset?: number
}

export interface EnterpriseProfileUpdate {
  legal_form?: string
  sector?: string
  country?: string
  region?: string
  registration_number?: string
  representative_name?: string
  website?: string
  email_contact?: string
  phone?: string
  employee_count?: number
  annual_revenue_text?: string
  annual_revenue_amount?: number
  size_category?: string
  year_founded?: number
  activity_description?: string
  notes?: string
  certifications?: string[]
  zones?: string[]
  nace_codes?: string[]
  partnership_types?: string[]
  user_keywords?: string[]
}

export interface MatchingRunCandidate {
  rank: number
  profil_id?: string | null
  org?: string | null
  rrf_score?: number | null
  rang_c1?: number | null
  rang_c2?: number | null
  rang_c4?: number | null
  passed_c3?: boolean | null
  score_c1_cosinus?: number | null
  score_c2_bm25?: number | null
  score_c4?: number | null
  contributions?: Record<string, number> | null
  priority_matches?: string[] | null
  c4_explanation?: {
    graph_support?: number
    priority_matches?: string[]
  } | null
  raison_c3?: string | null
  bass_shadow?: BassShadowResult | null
  payload: Record<string, unknown>
}

export interface MatchingRunSummary {
  run_id: string
  offre_id: string
  nb_candidats_c1?: number | null
  nb_candidats_c2?: number | null
  nb_apres_filtres_c3?: number | null
  nb_final?: number | null
  top_n_count: number
  created_at: string
}

export interface MatchingRunDetail extends MatchingRunSummary {
  matching_payload: Record<string, unknown>
  metadata: Record<string, unknown>
  candidates: MatchingRunCandidate[]
}

export interface OperationalFormValues {
  org: string
  secteur: string
  zone_implantation: string
  certif: string
  taille_effectif: string
  chiffre_affaires_annuel_mad: string
  partenaire: string
  zone_cible: string
  exigences_sectorielles: string
  certifications_requises: string
  preference_taille_partenaire: string
  montant: string
  duree: string
  obligation: string
  exclusivite: boolean
  confidentialite: boolean
}

export interface AdvisoryWorkspaceState {
  sessionId: string
  history: TranscriptEntry[]
  latestResponse: AdvisoryMessageResponse | null
}

export interface AuthWorkspaceState {
  accessToken: string | null
  user: AuthUser | null
}

export interface OperationalWorkspaceState {
  sessionId: string
  offreId: string | null
  history: TranscriptEntry[]
  latestResponse: DialogueMessageResponse | null
  lastMatchingResult: MatchingResult | null
  lastDocgenResult: DocgenResult | null
  lastDocgenContext: Record<string, unknown> | null
  formDraft: OperationalFormValues
}

export interface OfferRegistryItem {
  offreId: string
  sessionId: string
  title: string
  summary: string
  status: 'draft' | 'ready'
  updatedAt: string
  hasMatching: boolean
  hasDocuments: boolean
}

export interface PersistedOfferRegistryItem {
  offre_id: string
  session_id: string
  title: string
  summary: string
  status: 'draft' | 'ready'
  updated_at: string
  has_matching: boolean
  has_documents: boolean
  state?: string | null
  conversation_turns?: number | null
}

export interface BusinessOffer {
  offre_id: string
  session_id: string
  requester_enterprise_id?: string | null
  requester_enterprise_name?: string | null
  counterparty_enterprise_id?: string | null
  title: string
  summary: string
  status: string
  state?: string | null
  publication_status: 'draft' | 'published' | 'closed'
  published_at?: string | null
  submission_deadline?: string | null
  source_sector?: string | null
  partner_type?: string | null
  target_zone?: string | null
  partner_sector_requirement?: string | null
  partner_size_preference?: string | null
  duration_text?: string | null
  budget_text?: string | null
  budget_amount?: number | null
  exclusivity_text?: string | null
  confidentiality_text?: string | null
  company_certifications: string[]
  required_partner_certifications: string[]
  has_matching: boolean
  has_documents: boolean
  matching_candidates_count?: number | null
  review_summary?: string | null
  documents_count?: number | null
  submissions_count?: number | null
  has_public_rfp?: boolean
  /** Candidate documents published inside the RFP (empty when none/no RFP). */
  rfp_required_documents?: string[]
  created_at: string
  updated_at: string
}

export interface BusinessDocument {
  document_id: string
  offre_id: string
  session_id: string
  doc_type: string
  mode?: string | null
  status: string
  title: string
  document_text: string
  clauses_used?: number | null
  metadata: Record<string, unknown>
  context: Record<string, unknown>
  created_at: string
  updated_at: string
}

export interface Submission {
  submission_id: string
  offre_id: string
  applicant_enterprise_id?: string | null
  applicant_name?: string | null
  motivation?: string | null
  proposed_budget_text?: string | null
  proposed_budget_amount?: number | null
  status: string
  completeness_status: 'complete' | 'partial' | 'incomplete'
  completeness_missing: string[]
  risk_level?: 'low' | 'medium' | 'high' | null
  risk_score?: number | null
  risk_flags: string[]
  anomaly_shadow?: SubmissionAnomalyShadow | null
  matching_score?: number | null
  bass_score?: number | null
  payload: Record<string, unknown>
  created_at: string
  updated_at: string
}

export interface SubmissionAnomalyFactor {
  rank: number
  factor: string
  label: string
  observed_value: number
  shap_contribution_to_anomaly_signal: number
  effect: 'augmente_le_signal_d_anomalie' | 'reduit_le_signal_d_anomalie'
}

export interface SubmissionAnomalyShadow {
  mode: 'off' | 'shadow'
  status: 'disabled' | 'unavailable' | 'scored'
  decision_effect: 'none'
  automatic_decision: false
  interpretation: string
  scored_at?: string
  reason?: string
  model_schema?: string
  raw_score?: number
  calibrated_probability?: number
  calibrated_percentage?: number
  global_threshold?: number
  global_threshold_percentage?: number
  flagged_for_review?: boolean
  top_factors?: SubmissionAnomalyFactor[]
}

/** One candidature SENT by the connected enterprise, enriched with its offer. */
export interface SentSubmission extends Submission {
  offer_title?: string | null
  offer_summary?: string | null
  offer_deadline?: string | null
  offer_publication_status?: string | null
  offer_owner_enterprise_id?: string | null
  offer_owner_name?: string | null
}

export interface PublishOfferInput {
  submission_deadline?: string | null
}

/** One declared supporting document (proof set entry) attached to a submission. */
export interface SubmissionAttachment {
  category: string
  name: string
  size?: number | null
  content_type?: string | null
  content_base64?: string | null
  attachment_id?: string | null
  storage_path?: string | null
}

export interface CreateSubmissionInput {
  applicant_name?: string
  motivation: string
  proposed_budget_text?: string
  declared_items?: string[]
  certifications?: string[]
  references_text?: string
  contact_name?: string
  contact_email?: string
  contact_phone?: string
  attachments?: SubmissionAttachment[]
  payload?: Record<string, unknown>
}
