import type {
  AuthResponse,
  AdvisoryMessageRequest,
  AdvisoryMessageResponse,
  BusinessDocument,
  BusinessOffer,
  ChatMessageRecord,
  CreateSubmissionInput,
  DirectoryResult,
  DirectorySearchParams,
  DocumentPdfRequest,
  DialogueMessageRequest,
  DialogueMessageResponse,
  EnterpriseProfile,
  EnterpriseProfileUpdate,
  HealthResponse,
  LoginRequest,
  MatchingRunDetail,
  MatchingRunSummary,
  OperationalFormValues,
  PersistedOfferRegistryItem,
  PublishOfferInput,
  RegisterRequest,
  ResetRequest,
  SentSubmission,
  Submission,
} from '../types/api'

const DEFAULT_API_BASE_URL = (import.meta.env.VITE_DIALOGUE_API_BASE_URL ?? '').trim()

const FORM_FIELD_ORDER = [
  'org',
  'secteur',
  'zone',
  'zone_implantation',
  'nace',
  'certif',
  'taille_effectif',
  'chiffre_affaires_annuel_mad',
  'partenaire',
  'zone_cible',
  'exigences_sectorielles',
  'certifications_requises',
  'preference_taille_partenaire',
  'montant',
  'duree',
  'obligation',
  'exclusivite',
  'confidentialite',
] as const

export class ApiError extends Error {
  status: number

  payload: unknown

  constructor(message: string, status: number, payload?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.payload = payload
  }
}

export class FastApiClient {
  private baseUrl: string

  constructor(baseUrl = DEFAULT_API_BASE_URL) {
    this.baseUrl = baseUrl.replace(/\/$/, '')
  }

  async sendDialogueMessage(
    payload: DialogueMessageRequest,
    authToken?: string | null,
  ): Promise<DialogueMessageResponse> {
    return this.request<DialogueMessageResponse>('/api/dialogue/message', {
      method: 'POST',
      headers: buildAuthHeaders(authToken),
      body: JSON.stringify(payload),
    })
  }

  async sendAdvisoryMessage(
    payload: AdvisoryMessageRequest,
  ): Promise<AdvisoryMessageResponse> {
    return this.request<AdvisoryMessageResponse>('/api/advisory/message', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  }

  async getAdvisoryMessages(sessionId: string): Promise<ChatMessageRecord[]> {
    return this.request<ChatMessageRecord[]>(
      `/api/advisory/sessions/${encodeURIComponent(sessionId)}/messages`,
    )
  }

  async getDialogueMessages(
    sessionId: string,
    authToken?: string | null,
    offreId?: string | null,
  ): Promise<ChatMessageRecord[]> {
    const suffix = offreId ? `?offre_id=${encodeURIComponent(offreId)}` : ''
    return this.request<ChatMessageRecord[]>(
      `/api/dialogue/sessions/${encodeURIComponent(sessionId)}/messages${suffix}`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async resetDialogue(
    payload: ResetRequest,
    authToken?: string | null,
  ): Promise<{ session_id: string; offre_id: string; state: string }> {
    return this.request('/api/dialogue/reset', {
      method: 'POST',
      headers: buildAuthHeaders(authToken),
      body: JSON.stringify(payload),
    })
  }

  async getHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>('/health')
  }

  async getOffers(authToken?: string | null): Promise<PersistedOfferRegistryItem[]> {
    return this.request<PersistedOfferRegistryItem[]>('/api/dialogue/offers', {
      headers: buildAuthHeaders(authToken),
    })
  }

  async listFullOffers(authToken?: string | null): Promise<BusinessOffer[]> {
    return this.request<BusinessOffer[]>('/api/dialogue/offers/full', {
      headers: buildAuthHeaders(authToken),
    })
  }

  async listMarketplaceOffers(authToken?: string | null): Promise<BusinessOffer[]> {
    return this.request<BusinessOffer[]>('/api/dialogue/marketplace/offers', {
      headers: buildAuthHeaders(authToken),
    })
  }

  async getMarketplaceOfferDetail(
    offreId: string,
    authToken?: string | null,
  ): Promise<BusinessOffer> {
    return this.request<BusinessOffer>(
      `/api/dialogue/marketplace/offers/${encodeURIComponent(offreId)}`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async getMarketplaceOfferRfp(
    offreId: string,
    authToken?: string | null,
  ): Promise<BusinessDocument> {
    return this.request<BusinessDocument>(
      `/api/dialogue/marketplace/offers/${encodeURIComponent(offreId)}/rfp`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async getOfferDetail(
    offreId: string,
    authToken?: string | null,
  ): Promise<BusinessOffer> {
    return this.request<BusinessOffer>(
      `/api/dialogue/offers/${encodeURIComponent(offreId)}`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async publishOffer(
    offreId: string,
    payload: PublishOfferInput,
    authToken?: string | null,
  ): Promise<BusinessOffer> {
    return this.request<BusinessOffer>(
      `/api/dialogue/offers/${encodeURIComponent(offreId)}/publish`,
      {
        method: 'POST',
        headers: buildAuthHeaders(authToken),
        body: JSON.stringify(payload),
      },
    )
  }

  async closeOffer(
    offreId: string,
    authToken?: string | null,
  ): Promise<BusinessOffer> {
    return this.request<BusinessOffer>(
      `/api/dialogue/offers/${encodeURIComponent(offreId)}/close`,
      { method: 'POST', headers: buildAuthHeaders(authToken) },
    )
  }

  async listOfferDocuments(
    offreId: string,
    authToken?: string | null,
  ): Promise<BusinessDocument[]> {
    return this.request<BusinessDocument[]>(
      `/api/dialogue/offers/${encodeURIComponent(offreId)}/documents`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async listOfferSubmissions(
    offreId: string,
    authToken?: string | null,
  ): Promise<Submission[]> {
    return this.request<Submission[]>(
      `/api/dialogue/offers/${encodeURIComponent(offreId)}/submissions`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async createSubmission(
    offreId: string,
    payload: CreateSubmissionInput,
    authToken?: string | null,
  ): Promise<Submission> {
    return this.request<Submission>(
      `/api/dialogue/offers/${encodeURIComponent(offreId)}/submissions`,
      {
        method: 'POST',
        headers: buildAuthHeaders(authToken),
        body: JSON.stringify(payload),
      },
    )
  }

  async getSubmission(
    submissionId: string,
    authToken?: string | null,
  ): Promise<Submission> {
    return this.request<Submission>(
      `/api/dialogue/submissions/${encodeURIComponent(submissionId)}`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async listSentSubmissions(authToken?: string | null): Promise<SentSubmission[]> {
    return this.request<SentSubmission[]>('/api/dialogue/submissions/sent', {
      headers: buildAuthHeaders(authToken),
    })
  }

  async updateSubmissionStatus(
    submissionId: string,
    status: string,
    authToken?: string | null,
  ): Promise<Submission> {
    return this.request<Submission>(
      `/api/dialogue/submissions/${encodeURIComponent(submissionId)}/status`,
      {
        method: 'PATCH',
        headers: buildAuthHeaders(authToken),
        body: JSON.stringify({ status }),
      },
    )
  }

  async downloadSubmissionAttachment(
    submissionId: string,
    attachmentId: string,
    fallbackName: string,
    authToken?: string | null,
  ): Promise<{ blob: Blob; filename: string }> {
    const response = await fetch(
      `${this.baseUrl}/api/dialogue/submissions/${encodeURIComponent(
        submissionId,
      )}/attachments/${encodeURIComponent(attachmentId)}`,
      { headers: buildAuthHeaders(authToken) },
    )
    if (!response.ok) {
      const rawText = await response.text()
      throw new ApiError(rawText || 'Telechargement impossible.', response.status, rawText)
    }
    const blob = await response.blob()
    const filename = extractFilenameFromHeader(
      response.headers.get('content-disposition'),
      fallbackName,
    )
    return { blob, filename }
  }

  async getMyEnterprise(authToken?: string | null): Promise<EnterpriseProfile> {
    return this.request<EnterpriseProfile>('/api/enterprises/me', {
      headers: buildAuthHeaders(authToken),
    })
  }

  async updateMyEnterprise(
    payload: EnterpriseProfileUpdate,
    authToken?: string | null,
  ): Promise<EnterpriseProfile> {
    return this.request<EnterpriseProfile>('/api/enterprises/me', {
      method: 'PATCH',
      headers: buildAuthHeaders(authToken),
      body: JSON.stringify(payload),
    })
  }

  async getEnterprise(
    enterpriseId: string,
    authToken?: string | null,
  ): Promise<EnterpriseProfile> {
    return this.request<EnterpriseProfile>(
      `/api/enterprises/${encodeURIComponent(enterpriseId)}`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async searchDirectory(
    params: DirectorySearchParams,
    authToken?: string | null,
  ): Promise<DirectoryResult> {
    const query = new URLSearchParams()
    if (params.q) query.set('q', params.q)
    if (params.sector) query.set('sector', params.sector)
    if (params.zone) query.set('zone', params.zone)
    if (params.country) query.set('country', params.country)
    if (params.partnership_type) query.set('partnership_type', params.partnership_type)
    if (params.limit != null) query.set('limit', String(params.limit))
    if (params.offset != null) query.set('offset', String(params.offset))
    const suffix = query.toString() ? `?${query.toString()}` : ''
    return this.request<DirectoryResult>(`/api/directory/enterprises${suffix}`, {
      headers: buildAuthHeaders(authToken),
    })
  }

  async listMatchingRuns(
    offreId: string,
    authToken?: string | null,
  ): Promise<MatchingRunSummary[]> {
    return this.request<MatchingRunSummary[]>(
      `/api/dialogue/offers/${encodeURIComponent(offreId)}/matching-runs`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async getMatchingRun(
    runId: string,
    authToken?: string | null,
  ): Promise<MatchingRunDetail> {
    return this.request<MatchingRunDetail>(
      `/api/dialogue/matching-runs/${encodeURIComponent(runId)}`,
      { headers: buildAuthHeaders(authToken) },
    )
  }

  async downloadDocumentPdf(
    payload: DocumentPdfRequest,
    authToken?: string | null,
  ): Promise<{ blob: Blob; filename: string }> {
    const response = await fetch(`${this.baseUrl}/api/dialogue/documents/pdf`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...buildAuthHeaders(authToken),
      },
      body: JSON.stringify(payload),
    })

    if (!response.ok) {
      const rawText = await response.text()
      let errorPayload: unknown = rawText
      if (rawText) {
        try {
          errorPayload = JSON.parse(rawText)
        } catch {
          errorPayload = rawText
        }
      }
      throw new ApiError(
        extractErrorMessage(errorPayload, response.status),
        response.status,
        errorPayload,
      )
    }

    const blob = await response.blob()
    const filename = extractFilenameFromHeader(
      response.headers.get('Content-Disposition'),
      payload.doc_type,
    )
    return { blob, filename }
  }

  async register(payload: RegisterRequest): Promise<AuthResponse> {
    return this.request<AuthResponse>('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  }

  async login(payload: LoginRequest): Promise<AuthResponse> {
    return this.request<AuthResponse>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  }

  async getCurrentUser(authToken?: string | null): Promise<AuthResponse['user']> {
    return this.request<AuthResponse['user']>('/api/auth/me', {
      headers: buildAuthHeaders(authToken),
    })
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    }

    const response = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers,
    })

    const rawText = await response.text()
    let payload: unknown = null

    if (rawText) {
      try {
        payload = JSON.parse(rawText)
      } catch {
        payload = rawText
      }
    }

    if (!response.ok) {
      throw new ApiError(extractErrorMessage(payload, response.status), response.status, payload)
    }

    if (payload === null || typeof payload !== "object") {
      throw new ApiError('Le backend a renvoye une reponse inattendue.', response.status, payload)
    }

    return payload as T
  }
}

function buildAuthHeaders(authToken?: string | null): Record<string, string> {
  const normalizedToken = String(authToken ?? '').trim()
  if (!normalizedToken) {
    return {}
  }
  return { Authorization: `Bearer ${normalizedToken}` }
}

export function buildDialoguePayload(input: {
  sessionId: string
  offreId?: string | null
  message?: string
  formValues?: OperationalFormValues
}): DialogueMessageRequest {
  const sessionId = input.sessionId.trim()
  const message = cleanTextValue(input.message)
  const formPayload = input.formValues ? buildFormPayload(input.formValues) : undefined

  if (!sessionId) {
    throw new Error('Le session_id est requis.')
  }

  if (!message && !formPayload) {
    throw new Error('Saisissez un message ou un formulaire avant envoi.')
  }

  return {
    session_id: sessionId,
    ...(message ? { message } : {}),
    ...(input.offreId ? { offre_id: input.offreId } : {}),
    ...(formPayload ? { form_payload: formPayload } : {}),
  }
}

export function buildAdvisoryPayload(input: {
  sessionId: string
  message: string
}): AdvisoryMessageRequest {
  const sessionId = input.sessionId.trim()
  const message = cleanTextValue(input.message)

  if (!sessionId || !message) {
    throw new Error('Une session et une question sont requises.')
  }

  return {
    session_id: sessionId,
    message,
  }
}

export function buildResetPayload(input: {
  sessionId: string
  offreId?: string | null
}): ResetRequest {
  const sessionId = input.sessionId.trim()
  if (!sessionId) {
    throw new Error('Le session_id est requis pour reinitialiser la conversation.')
  }

  return {
    session_id: sessionId,
    ...(input.offreId ? { offre_id: input.offreId } : {}),
  }
}

export function buildFormPayload(values: OperationalFormValues): Record<string, unknown> | undefined {
  const payload: Record<string, unknown> = {}
  const rawValues: Record<string, unknown> = {
    org: values.org,
    secteur: values.secteur,
    zone_implantation: values.zone_implantation,
    certif: values.certif,
    taille_effectif: values.taille_effectif,
    chiffre_affaires_annuel_mad: values.chiffre_affaires_annuel_mad,
    partenaire: values.partenaire,
    zone_cible: values.zone_cible,
    exigences_sectorielles: values.exigences_sectorielles,
    certifications_requises: values.certifications_requises,
    preference_taille_partenaire: values.preference_taille_partenaire,
    montant: values.montant,
    duree: values.duree,
    obligation: values.obligation,
    exclusivite: values.exclusivite,
    confidentialite: values.confidentialite,
  }

  for (const fieldName of FORM_FIELD_ORDER) {
    const rawValue = rawValues[fieldName]

    if (fieldName === 'certif' || fieldName === 'certifications_requises') {
      const splitValues = splitCommaSeparatedValues(rawValue)
      if (splitValues.length > 0) {
        payload[fieldName] = splitValues
      }
      continue
    }

    if (typeof rawValue === 'boolean') {
      if (rawValue) {
        payload[fieldName] = rawValue
      }
      continue
    }

    const cleanedValue = cleanTextValue(rawValue)
    if (cleanedValue) {
      payload[fieldName] = cleanedValue
    }
  }

  return Object.keys(payload).length > 0 ? payload : undefined
}

export function buildSubmissionPreview(input: {
  message?: string
  formValues?: OperationalFormValues
}): string {
  const message = cleanTextValue(input.message)
  const formPayload = input.formValues ? buildFormPayload(input.formValues) : undefined

  if (message && !formPayload) {
    return message
  }

  if (!message && formPayload) {
    return `Formulaire soumis: ${Object.keys(formPayload).join(', ')}`
  }

  if (message && formPayload) {
    return `${message}\n\nFormulaire joint: ${Object.keys(formPayload).join(', ')}`
  }

  return ''
}

export function createSessionId(): string {
  return crypto.randomUUID()
}

export function defaultOperationalFormValues(): OperationalFormValues {
  return {
    org: '',
    secteur: '',
    zone_implantation: '',
    certif: '',
    taille_effectif: '',
    chiffre_affaires_annuel_mad: '',
    partenaire: '',
    zone_cible: '',
    exigences_sectorielles: '',
    certifications_requises: '',
    preference_taille_partenaire: '',
    montant: '',
    duree: '',
    obligation: '',
    exclusivite: false,
    confidentialite: false,
  }
}

function splitCommaSeparatedValues(value: unknown): string[] {
  const cleanedValue = cleanTextValue(value)
  if (!cleanedValue) {
    return []
  }

  return cleanedValue
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean)
}

function cleanTextValue(value: unknown): string {
  return typeof value === 'string'
    ? value.trim().replace(/\s+/g, ' ')
    : String(value ?? '').trim().replace(/\s+/g, ' ')
}

function extractErrorMessage(payload: unknown, status: number): string {
  if (payload && typeof payload === 'object') {
    const dictionary = payload as Record<string, unknown>
    if (typeof dictionary.detail === 'string' && dictionary.detail.trim()) {
      return dictionary.detail.trim()
    }
    if (Array.isArray(dictionary.detail)) {
      const validationMessage = formatValidationErrors(dictionary.detail)
      if (validationMessage) {
        return validationMessage
      }
    }
    if (
      dictionary.detail &&
      typeof dictionary.detail === 'object' &&
      typeof (dictionary.detail as Record<string, unknown>).message === 'string'
    ) {
      return ((dictionary.detail as Record<string, unknown>).message as string).trim()
    }
    if (typeof dictionary.message === 'string' && dictionary.message.trim()) {
      return dictionary.message.trim()
    }
  }

  if (typeof payload === 'string' && payload.trim()) {
    return payload.trim()
  }

  return `Appel API en echec (${status}).`
}

function formatValidationErrors(detail: unknown[]): string | null {
  const messages = detail
    .map((item) => {
      if (!item || typeof item !== 'object') {
        return ''
      }

      const entry = item as Record<string, unknown>
      const rawMessage =
        typeof entry.msg === 'string'
          ? entry.msg.trim()
          : typeof entry.message === 'string'
            ? entry.message.trim()
            : ''
      if (!rawMessage) {
        return ''
      }

      const location = Array.isArray(entry.loc)
        ? entry.loc
            .map((segment) => String(segment ?? '').trim())
            .filter(Boolean)
            .join(' > ')
        : ''

      return location ? `${location}: ${rawMessage}` : rawMessage
    })
    .filter(Boolean)

  if (messages.length === 0) {
    return null
  }

  return messages.join(' | ')
}

function extractFilenameFromHeader(
  headerValue: string | null,
  docType: string,
): string {
  const fallback = `${cleanTextValue(docType || 'document').toLowerCase() || 'document'}.pdf`
  if (!headerValue) {
    return fallback
  }

  const match = headerValue.match(/filename="?([^"]+)"?/i)
  if (!match?.[1]) {
    return fallback
  }

  return match[1].trim() || fallback
}
