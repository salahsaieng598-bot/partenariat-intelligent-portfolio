import {
  startTransition,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react'

import {
  ApiError,
  FastApiClient,
  buildAdvisoryPayload,
  buildDialoguePayload,
  buildResetPayload,
  buildSubmissionPreview,
  createSessionId,
  defaultOperationalFormValues,
} from '../lib/api'
import { usePersistentState } from './usePersistentState'
import type {
  AdvisoryWorkspaceState,
  AuthResponse,
  AuthWorkspaceState,
  ChatMessageRecord,
  DialogueMessageResponse,
  HealthResponse,
  LoginRequest,
  OfferRegistryItem,
  OperationalFormValues,
  OperationalWorkspaceState,
  RegisterRequest,
  TranscriptEntry,
} from '../types/api'

const advisoryStorageKey = 'pi-advisory-workspace'
const operationalStorageKey = 'pi-operational-workspace'
const authStorageKey = 'pi-auth-workspace'

export type ChatMode = 'advisory' | 'operational'

export interface ChatDockState {
  open: boolean
  mode: ChatMode
  /** Focused publication-assist mode (Phase C), only meaningful in operational mode. */
  publication: boolean
  /** Human label of the offer the operational thread is currently bound to. */
  offerLabel: string | null
}

export interface PlatformUiState {
  authPending: boolean
  authError: string | null
  advisoryPending: boolean
  advisoryError: string | null
  operationalPending: boolean
  operationalError: string | null
  healthPending: boolean
  healthError: string | null
  health: HealthResponse | null
}

export interface PlatformState {
  auth: AuthWorkspaceState
  advisory: AdvisoryWorkspaceState
  operational: OperationalWorkspaceState
  offers: OfferRegistryItem[]
  ui: PlatformUiState
  isAuthenticated: boolean
  login: (credentials: LoginRequest) => Promise<void>
  register: (payload: RegisterRequest) => Promise<void>
  logout: () => void
  refreshCurrentUser: () => Promise<void>
  sendAdvisoryMessage: (message: string) => Promise<void>
  sendOperationalMessage: (message: string) => Promise<void>
  submitOperationalForm: (values: OperationalFormValues) => Promise<void>
  updateOperationalForm: (patch: Partial<OperationalFormValues>) => void
  resetOperationalSession: () => Promise<void>
  refreshHealth: () => Promise<void>
  chat: ChatDockState
  bindOffer: (offer: { offre_id: string; session_id: string }) => void
  openAdvisoryChat: () => void
  openOperationalChat: () => void
  startNewOperationalOffer: () => void
  openOfferChat: (
    offer: { offre_id: string; session_id: string; title?: string | null },
    options?: { publication?: boolean },
  ) => void
  closeChat: () => void
  setChatOpen: (open: boolean) => void
  setPublicationMode: (publication: boolean) => void
  publishCurrentOffer: (offreId: string, deadline: string | null) => Promise<boolean>
  generateRfpFromPublication: (fields: Record<string, unknown>) => Promise<boolean>
}

export function usePlatformState(): PlatformState {
  const client = useMemo(() => new FastApiClient(), [])
  const [auth, setAuth] = usePersistentState<AuthWorkspaceState>(authStorageKey, () => ({
    accessToken: null,
    user: null,
  }))
  const [advisory, setAdvisory] = usePersistentState<AdvisoryWorkspaceState>(
    advisoryStorageKey,
    () => ({
      sessionId: createSessionId(),
      history: [],
      latestResponse: null,
    }),
  )
  const [operational, setOperational] = usePersistentState<OperationalWorkspaceState>(
    operationalStorageKey,
    () => buildInitialOperationalState(),
  )
  const [offers, setOffers] = useState<OfferRegistryItem[]>([])
  // Global contextual chat dock (one shared shell): advisory vs operational mode,
  // optional focused publication-assist mode, and the current offer label shown
  // in the operational header. The operational *thread binding* itself lives in
  // `operational` (session_id + offre_id) — this slice is only UX state.
  const [chat, setChat] = useState<ChatDockState>({
    open: false,
    mode: 'advisory',
    publication: false,
    offerLabel: null,
  })
  const [ui, setUi] = useState<PlatformUiState>({
    authPending: false,
    authError: null,
    advisoryPending: false,
    advisoryError: null,
    operationalPending: false,
    operationalError: null,
    healthPending: false,
    healthError: null,
    health: null,
  })

  const isAuthenticated = Boolean(auth.accessToken && auth.user)

  const logout = useCallback(() => {
    startTransition(() => {
      setAuth({ accessToken: null, user: null })
      setOffers([])
      setOperational(buildInitialOperationalState())
    })
  }, [setAuth, setOperational])

  const handleUnauthorized = useCallback(
    (error: unknown) => {
      if (error instanceof ApiError && error.status === 401) {
        logout()
        setUi((previous) => ({
          ...previous,
          authError: 'Votre session a expire. Reconnectez-vous pour reprendre le workspace offre.',
        }))
        return true
      }
      return false
    },
    [logout],
  )

  const refreshHealth = useCallback(async () => {
    setUi((previous) => ({
      ...previous,
      healthPending: true,
      healthError: null,
    }))

    try {
      const health = await client.getHealth()
      setUi((previous) => ({
        ...previous,
        healthPending: false,
        health,
      }))
    } catch (error) {
      setUi((previous) => ({
        ...previous,
        healthPending: false,
        healthError: getErrorMessage(error),
      }))
    }
  }, [client])

  const refreshCurrentUser = useCallback(async () => {
    if (!auth.accessToken) {
      return
    }

    setUi((previous) => ({
      ...previous,
      authPending: true,
      authError: null,
    }))

    try {
      const user = await client.getCurrentUser(auth.accessToken)
      startTransition(() => {
        setAuth((previous) => ({
          ...previous,
          user,
        }))
      })
    } catch (error) {
      if (!handleUnauthorized(error)) {
        setUi((previous) => ({
          ...previous,
          authError: getErrorMessage(error),
        }))
      }
    } finally {
      setUi((previous) => ({
        ...previous,
        authPending: false,
      }))
    }
  }, [auth.accessToken, client, handleUnauthorized, setAuth])

  const refreshOffers = useCallback(async () => {
    if (!auth.accessToken) {
      startTransition(() => {
        setOffers([])
      })
      return
    }

    try {
      const persistedOffers = await client.getOffers(auth.accessToken)
      startTransition(() => {
        setOffers(persistedOffers.map(mapPersistedOffer))
      })
    } catch (error) {
      if (!handleUnauthorized(error)) {
        setUi((previous) => ({
          ...previous,
          operationalError: previous.operationalError ?? getErrorMessage(error),
        }))
      }
    }
  }, [auth.accessToken, client, handleUnauthorized])

  useEffect(() => {
    void refreshHealth()
  }, [refreshHealth])

  useEffect(() => {
    if (!auth.accessToken) {
      startTransition(() => {
        setOffers([])
      })
      return
    }
    void refreshCurrentUser()
    void refreshOffers()
  }, [auth.accessToken, refreshCurrentUser, refreshOffers])

  // Hydrate the advisory thread from the backend. Advisory is a public,
  // session/workspace-scoped thread (keyed by the local session id), so no token
  // is sent. The server is the source of truth; local storage is only a fallback
  // when the server has no history yet. Hydration runs once per session and
  // REPLACES (never appends to) the local transcript, so reloading cannot
  // duplicate messages that are already present locally.
  const hydratedAdvisoryRef = useRef<string | null>(null)
  useEffect(() => {
    const sessionId = advisory.sessionId
    if (!sessionId || hydratedAdvisoryRef.current === sessionId) {
      return
    }
    hydratedAdvisoryRef.current = sessionId
    let cancelled = false
    void (async () => {
      try {
        const records = await client.getAdvisoryMessages(sessionId)
        if (cancelled || records.length === 0) {
          return
        }
        startTransition(() => {
          setAdvisory((previous) => ({
            ...previous,
            history: records.map(mapChatRecord),
          }))
        })
      } catch {
        // Keep the local-storage fallback when the backend is unreachable.
      }
    })()
    return () => {
      cancelled = true
    }
  }, [advisory.sessionId, client, setAdvisory])

  // Hydrate the operational thread for the authenticated owner of the session.
  // Like advisory, hydration runs once per (token, session) and REPLACES the
  // local transcript, so a reload never duplicates already-present messages.
  const hydratedOperationalRef = useRef<string | null>(null)
  useEffect(() => {
    const sessionId = operational.sessionId
    const token = auth.accessToken
    if (!token || !sessionId) {
      return
    }
    const hydrationKey = `${token}:${sessionId}`
    if (hydratedOperationalRef.current === hydrationKey) {
      return
    }
    hydratedOperationalRef.current = hydrationKey
    let cancelled = false
    void (async () => {
      try {
        const records = await client.getDialogueMessages(sessionId, token)
        if (cancelled || records.length === 0) {
          return
        }
        startTransition(() => {
          setOperational((previous) => ({
            ...previous,
            history: records.map(mapChatRecord),
          }))
        })
      } catch (error) {
        handleUnauthorized(error)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [auth.accessToken, operational.sessionId, client, setOperational, handleUnauthorized])

  const applyAuthResponse = useCallback(
    (response: AuthResponse) => {
      startTransition(() => {
        setAuth({
          accessToken: response.access_token,
          user: response.user,
        })
        setOffers([])
        setOperational(buildInitialOperationalState())
      })
    },
    [setAuth, setOperational],
  )

  const login = useCallback(
    async (credentials: LoginRequest) => {
      setUi((previous) => ({
        ...previous,
        authPending: true,
        authError: null,
      }))

      try {
        const response = await client.login(credentials)
        applyAuthResponse(response)
      } catch (error) {
        setUi((previous) => ({
          ...previous,
          authError: getErrorMessage(error),
        }))
      } finally {
        setUi((previous) => ({
          ...previous,
          authPending: false,
        }))
      }
    },
    [applyAuthResponse, client],
  )

  const register = useCallback(
    async (payload: RegisterRequest) => {
      setUi((previous) => ({
        ...previous,
        authPending: true,
        authError: null,
      }))

      try {
        const response = await client.register(payload)
        applyAuthResponse(response)
      } catch (error) {
        setUi((previous) => ({
          ...previous,
          authError: getErrorMessage(error),
        }))
      } finally {
        setUi((previous) => ({
          ...previous,
          authPending: false,
        }))
      }
    },
    [applyAuthResponse, client],
  )

  const sendAdvisoryMessage = useCallback(
    async (message: string) => {
      setUi((previous) => ({
        ...previous,
        advisoryPending: true,
        advisoryError: null,
      }))

      try {
        const response = await client.sendAdvisoryMessage(
          buildAdvisoryPayload({
            sessionId: advisory.sessionId,
            message,
          }),
        )

        const nextHistory = [
          ...advisory.history,
          createTranscriptEntry('user', message),
          createTranscriptEntry('assistant', response.reply),
        ]

        startTransition(() => {
          setAdvisory({
            ...advisory,
            history: nextHistory,
            latestResponse: response,
          })
        })
      } catch (error) {
        setUi((previous) => ({
          ...previous,
          advisoryError: getErrorMessage(error),
        }))
      } finally {
        setUi((previous) => ({
          ...previous,
          advisoryPending: false,
        }))
      }
    },
    [advisory, client, setAdvisory],
  )

  const sendOperationalMessage = useCallback(
    async (message: string) => {
      if (!auth.accessToken) {
        setUi((previous) => ({
          ...previous,
          authError: "Connectez-vous pour utiliser l'Assistant Offre.",
        }))
        return
      }

      setUi((previous) => ({
        ...previous,
        operationalPending: true,
        operationalError: null,
      }))

      try {
        const response = await client.sendDialogueMessage(
          buildDialoguePayload({
            sessionId: operational.sessionId,
            offreId: operational.offreId,
            message,
          }),
          auth.accessToken,
        )

        startTransition(() => {
          const nextState = mergeOperationalResponse(operational, response, {
            message,
          })
          setOperational(nextState)
          setOffers((previous) => upsertOffer(previous, response))
        })
      } catch (error) {
        if (!handleUnauthorized(error)) {
          setUi((previous) => ({
            ...previous,
            operationalError: getErrorMessage(error),
          }))
        }
      } finally {
        setUi((previous) => ({
          ...previous,
          operationalPending: false,
        }))
      }
    },
    [auth.accessToken, client, handleUnauthorized, operational, setOperational],
  )

  const submitOperationalForm = useCallback(
    async (values: OperationalFormValues) => {
      if (!auth.accessToken) {
        setUi((previous) => ({
          ...previous,
          authError: "Connectez-vous pour utiliser l'Assistant Offre.",
        }))
        return
      }

      setUi((previous) => ({
        ...previous,
        operationalPending: true,
        operationalError: null,
      }))

      try {
        const response = await client.sendDialogueMessage(
          buildDialoguePayload({
            sessionId: operational.sessionId,
            offreId: operational.offreId,
            formValues: values,
          }),
          auth.accessToken,
        )

        startTransition(() => {
          const nextState = mergeOperationalResponse(operational, response, {
            formValues: values,
          })
          setOperational({
            ...nextState,
            formDraft: values,
          })
          setOffers((previous) => upsertOffer(previous, response))
        })
      } catch (error) {
        if (!handleUnauthorized(error)) {
          setUi((previous) => ({
            ...previous,
            operationalError: getErrorMessage(error),
          }))
        }
      } finally {
        setUi((previous) => ({
          ...previous,
          operationalPending: false,
        }))
      }
    },
    [auth.accessToken, client, handleUnauthorized, operational, setOperational],
  )

  const updateOperationalForm = useCallback(
    (patch: Partial<OperationalFormValues>) => {
      startTransition(() => {
        setOperational((previous) => ({
          ...previous,
          formDraft: {
            ...previous.formDraft,
            ...patch,
          },
        }))
      })
    },
    [setOperational],
  )

  const resetOperationalSession = useCallback(async () => {
    if (!auth.accessToken) {
      setUi((previous) => ({
        ...previous,
        authError: "Connectez-vous pour reutiliser l'Assistant Offre.",
      }))
      return
    }

    setUi((previous) => ({
      ...previous,
      operationalPending: true,
      operationalError: null,
    }))

    try {
      const response = await client.resetDialogue(
        buildResetPayload({
          sessionId: operational.sessionId,
          offreId: operational.offreId,
        }),
        auth.accessToken,
      )

      startTransition(() => {
        setOperational({
          ...buildInitialOperationalState(),
          sessionId: response.session_id,
          offreId: response.offre_id,
        })
      })
    } catch (error) {
      if (!handleUnauthorized(error)) {
        setUi((previous) => ({
          ...previous,
          operationalError: getErrorMessage(error),
        }))
      }
    } finally {
      setUi((previous) => ({
        ...previous,
        operationalPending: false,
      }))
    }
  }, [auth.accessToken, client, handleUnauthorized, operational.offreId, operational.sessionId, setOperational])

  // ---- Global contextual chat dock controls (Phase B) ----------------------

  const openAdvisoryChat = useCallback(() => {
    setChat({ open: true, mode: 'advisory', publication: false, offerLabel: null })
  }, [])

  const openOperationalChat = useCallback(() => {
    // Generic operational mode (e.g. the /offre new-offer construction surface).
    setChat((previous) => ({ ...previous, open: true, mode: 'operational', publication: false }))
  }, [])

  const startNewOperationalOffer = useCallback(() => {
    // Explicitly start a fresh operational thread for a NEW offer. This is the
    // safe entrypoint used by the sidebar "Offre" navigation and the page CTA so
    // the user never edits a previously opened offer by accident.
    startTransition(() => {
      setOperational(buildInitialOperationalState())
      setChat((previous) => ({
        ...previous,
        mode: 'operational',
        publication: false,
        offerLabel: null,
      }))
    })
  }, [setOperational])

  const bindOffer = useCallback<PlatformState['bindOffer']>(
    (offer) => {
      // Phase A core: rebind the operational workspace to this offer's persisted
      // thread (session_id + offre_id). The operational hydration effect then
      // restores the transcript from backend storage. Re-binding the *same* offer
      // keeps the in-memory transcript (avoids a needless refetch/flash). Used by
      // both the chat entrypoint and the matching entrypoint so they share one
      // offer context (1 operational thread = 1 offer).
      setOperational((previous) => {
        if (
          previous.sessionId === offer.session_id &&
          previous.offreId === offer.offre_id
        ) {
          return previous
        }
        return {
          ...buildInitialOperationalState(),
          sessionId: offer.session_id,
          offreId: offer.offre_id,
          formDraft: previous.formDraft,
        }
      })
    },
    [setOperational],
  )

  const openOfferChat = useCallback<PlatformState['openOfferChat']>(
    (offer, options) => {
      startTransition(() => {
        bindOffer(offer)
        setChat({
          open: true,
          mode: 'operational',
          publication: Boolean(options?.publication),
          offerLabel: (offer.title ?? '').trim() || `Offre ${offer.offre_id.slice(0, 8)}`,
        })
      })
    },
    [bindOffer],
  )

  const closeChat = useCallback(() => {
    setChat((previous) => ({ ...previous, open: false, publication: false }))
  }, [])

  const setChatOpen = useCallback((open: boolean) => {
    setChat((previous) => ({ ...previous, open }))
  }, [])

  const setPublicationMode = useCallback((publication: boolean) => {
    setChat((previous) => ({ ...previous, publication }))
  }, [])

  const publishCurrentOffer = useCallback(
    async (offreId: string, deadline: string | null): Promise<boolean> => {
      if (!auth.accessToken) {
        return false
      }
      try {
        await client.publishOffer(
          offreId,
          { submission_deadline: deadline },
          auth.accessToken,
        )
        return true
      } catch (error) {
        handleUnauthorized(error)
        return false
      }
    },
    [auth.accessToken, client, handleUnauthorized],
  )

  const generateRfpFromPublication = useCallback(
    async (fields: Record<string, unknown>): Promise<boolean> => {
      // Phase C handoff fix: the publication modal already collected the RFP
      // publication fields. We (1) SEED them into the operational dialogue state
      // (canonical field keys), then (2) trigger the RFP generation. Because the
      // required slots are now filled, the doc-gen flow runs in one shot instead
      // of re-asking the deadline / looping on the same questions.
      if (!auth.accessToken) {
        return false
      }
      const offreId = operational.offreId
      setUi((previous) => ({
        ...previous,
        operationalPending: true,
        operationalError: null,
      }))
      try {
        await client.sendDialogueMessage(
          {
            session_id: operational.sessionId,
            ...(offreId ? { offre_id: offreId } : {}),
            form_payload: fields,
          },
          auth.accessToken,
        )
        const response = await client.sendDialogueMessage(
          {
            session_id: operational.sessionId,
            ...(offreId ? { offre_id: offreId } : {}),
            message: "Generer un RFP (appel d'offres) a partir de l'offre publiee.",
          },
          auth.accessToken,
        )
        startTransition(() => {
          setOperational((previous) =>
            mergeOperationalResponse(previous, response, {
              message: "Generer un RFP a partir de l'offre",
            }),
          )
        })
        return true
      } catch (error) {
        handleUnauthorized(error)
        return false
      } finally {
        setUi((previous) => ({ ...previous, operationalPending: false }))
      }
    },
    [
      auth.accessToken,
      client,
      handleUnauthorized,
      operational.offreId,
      operational.sessionId,
      setOperational,
    ],
  )

  return {
    auth,
    advisory,
    operational,
    offers,
    ui,
    isAuthenticated,
    login,
    register,
    logout,
    refreshCurrentUser,
    sendAdvisoryMessage,
    sendOperationalMessage,
    submitOperationalForm,
    updateOperationalForm,
    resetOperationalSession,
    refreshHealth,
    chat,
    bindOffer,
    openAdvisoryChat,
    openOperationalChat,
    startNewOperationalOffer,
    openOfferChat,
    closeChat,
    setChatOpen,
    setPublicationMode,
    publishCurrentOffer,
    generateRfpFromPublication,
  }
}

function buildInitialOperationalState(): OperationalWorkspaceState {
  return {
    sessionId: createSessionId(),
    offreId: null,
    history: [],
    latestResponse: null,
    lastMatchingResult: null,
    lastDocgenResult: null,
    lastDocgenContext: null,
    formDraft: defaultOperationalFormValues(),
  }
}

function mergeOperationalResponse(
  current: OperationalWorkspaceState,
  response: DialogueMessageResponse,
  submission: {
    message?: string
    formValues?: OperationalFormValues
  },
): OperationalWorkspaceState {
  const preview = buildSubmissionPreview(submission)
  const nextHistory = preview
    ? [
        ...current.history,
        createTranscriptEntry('user', preview),
        createTranscriptEntry('assistant', response.reply),
      ]
    : [...current.history, createTranscriptEntry('assistant', response.reply)]

  return {
    ...current,
    offreId: response.offre_id ?? current.offreId,
    history: nextHistory,
    latestResponse: response,
    lastMatchingResult: response.matching_result ?? current.lastMatchingResult,
    lastDocgenResult: response.docgen_result ?? current.lastDocgenResult,
    lastDocgenContext: response.docgen_context ?? current.lastDocgenContext,
  }
}

function upsertOffer(
  previousOffers: OfferRegistryItem[],
  response: DialogueMessageResponse,
): OfferRegistryItem[] {
  const offerId = response.offre_id
  if (!offerId) {
    return previousOffers
  }

  const nextEntry: OfferRegistryItem = {
    offreId: offerId,
    sessionId: response.session_id,
    title: buildOfferTitle(response),
    summary: buildOfferSummary(response),
    status: mapDialogueStateToOfferStatus(response.state),
    updatedAt: new Date().toISOString(),
    hasMatching: Boolean(response.matching_result),
    hasDocuments: Boolean(response.docgen_result),
  }

  const remaining = previousOffers.filter((offer) => offer.offreId !== offerId)
  return [nextEntry, ...remaining].sort((left, right) =>
    right.updatedAt.localeCompare(left.updatedAt),
  )
}

function mapPersistedOffer(offer: {
  offre_id: string
  session_id: string
  title: string
  summary: string
  status: 'draft' | 'ready'
  updated_at: string
  has_matching: boolean
  has_documents: boolean
}): OfferRegistryItem {
  return {
    offreId: offer.offre_id,
    sessionId: offer.session_id,
    title: offer.title,
    summary: offer.summary,
    status: offer.status,
    updatedAt: offer.updated_at,
    hasMatching: offer.has_matching,
    hasDocuments: offer.has_documents,
  }
}

function buildOfferTitle(response: DialogueMessageResponse): string {
  const dialogueState = response.offre_json?.dialogue_state ?? {}
  const orgName = readDialogueSlot(dialogueState, 'org_name')
  const partnerType = readDialogueSlot(dialogueState, 'type_partenaire_recherche')
  const zone = readDialogueSlot(dialogueState, 'zone_cible')

  if (partnerType && zone) {
    return `${partnerType} - ${zone}`
  }
  if (orgName && partnerType) {
    return `${orgName} / ${partnerType}`
  }
  if (response.review_summary) {
    return response.review_summary.split('\n')[0]?.trim() || `Offre ${response.offre_id}`
  }
  return `Offre ${response.offre_id}`
}

function buildOfferSummary(response: DialogueMessageResponse): string {
  const lines = [
    response.review_summary,
    response.reply,
    readDialogueSlot(response.offre_json?.dialogue_state ?? {}, 'secteur_activite'),
  ].filter(Boolean)

  return lines.join(' ').slice(0, 220)
}

function mapDialogueStateToOfferStatus(state: string): 'draft' | 'ready' {
  return state === 'offer_review' || state === 'complete' ? 'ready' : 'draft'
}

function readDialogueSlot(
  dialogueState: Record<string, { value?: string | string[] | null }>,
  key: string,
): string {
  const rawValue = dialogueState[key]?.value
  if (Array.isArray(rawValue)) {
    return rawValue.filter(Boolean).join(', ')
  }
  return typeof rawValue === 'string' ? rawValue : ''
}

function mapChatRecord(record: ChatMessageRecord): TranscriptEntry {
  return {
    id: record.message_id,
    role: record.role,
    content: record.content,
    createdAt: record.created_at,
  }
}

function createTranscriptEntry(
  role: TranscriptEntry['role'],
  content: string,
): TranscriptEntry {
  return {
    id: createSessionId(),
    role,
    content,
    createdAt: new Date().toISOString(),
  }
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Une erreur inconnue est survenue.'
}
