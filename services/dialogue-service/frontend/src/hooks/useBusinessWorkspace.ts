import { useCallback, useEffect, useMemo, useState } from 'react'

import { FastApiClient } from '../lib/api'
import type {
  BusinessDocument,
  BusinessOffer,
  CreateSubmissionInput,
  SentSubmission,
  Submission,
} from '../types/api'

interface BusinessWorkspaceState {
  offers: BusinessOffer[]
  marketplace: BusinessOffer[]
  sentSubmissions: SentSubmission[]
  offersPending: boolean
  marketplacePending: boolean
  sentSubmissionsPending: boolean
  error: string | null
  refreshOffers: () => Promise<void>
  refreshMarketplace: () => Promise<void>
  refreshSentSubmissions: () => Promise<void>
  publishOffer: (offreId: string, deadline?: string | null) => Promise<BusinessOffer | null>
  closeOffer: (offreId: string) => Promise<BusinessOffer | null>
  listSubmissions: (offreId: string) => Promise<Submission[]>
  listDocuments: (offreId: string) => Promise<BusinessDocument[]>
  createSubmission: (
    offreId: string,
    payload: CreateSubmissionInput,
  ) => Promise<Submission | null>
  updateSubmissionStatus: (
    submissionId: string,
    status: string,
  ) => Promise<Submission | null>
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Une erreur inconnue est survenue.'
}

export function useBusinessWorkspace(authToken: string | null): BusinessWorkspaceState {
  const client = useMemo(() => new FastApiClient(), [])
  const [offers, setOffers] = useState<BusinessOffer[]>([])
  const [marketplace, setMarketplace] = useState<BusinessOffer[]>([])
  const [sentSubmissions, setSentSubmissions] = useState<SentSubmission[]>([])
  const [offersPending, setOffersPending] = useState(false)
  const [marketplacePending, setMarketplacePending] = useState(false)
  const [sentSubmissionsPending, setSentSubmissionsPending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refreshOffers = useCallback(async () => {
    if (!authToken) {
      setOffers([])
      return
    }
    setOffersPending(true)
    setError(null)
    try {
      setOffers(await client.listFullOffers(authToken))
    } catch (caught) {
      setError(getErrorMessage(caught))
    } finally {
      setOffersPending(false)
    }
  }, [authToken, client])

  const refreshMarketplace = useCallback(async () => {
    if (!authToken) {
      setMarketplace([])
      return
    }
    setMarketplacePending(true)
    setError(null)
    try {
      setMarketplace(await client.listMarketplaceOffers(authToken))
    } catch (caught) {
      setError(getErrorMessage(caught))
    } finally {
      setMarketplacePending(false)
    }
  }, [authToken, client])

  const refreshSentSubmissions = useCallback(async () => {
    if (!authToken) {
      setSentSubmissions([])
      return
    }
    setSentSubmissionsPending(true)
    try {
      setSentSubmissions(await client.listSentSubmissions(authToken))
    } catch (caught) {
      setError(getErrorMessage(caught))
    } finally {
      setSentSubmissionsPending(false)
    }
  }, [authToken, client])

  const updateSubmissionStatus = useCallback(
    async (submissionId: string, status: string) => {
      if (!authToken) {
        return null
      }
      setError(null)
      try {
        const updated = await client.updateSubmissionStatus(submissionId, status, authToken)
        setSentSubmissions((previous) =>
          previous.map((item) =>
            item.submission_id === submissionId ? { ...item, ...updated } : item,
          ),
        )
        return updated
      } catch (caught) {
        setError(getErrorMessage(caught))
        return null
      }
    },
    [authToken, client],
  )

  const publishOffer = useCallback(
    async (offreId: string, deadline?: string | null) => {
      if (!authToken) {
        return null
      }
      setError(null)
      try {
        const updated = await client.publishOffer(
          offreId,
          { submission_deadline: deadline ?? null },
          authToken,
        )
        setOffers((previous) =>
          previous.map((offer) => (offer.offre_id === offreId ? updated : offer)),
        )
        return updated
      } catch (caught) {
        setError(getErrorMessage(caught))
        return null
      }
    },
    [authToken, client],
  )

  const closeOffer = useCallback(
    async (offreId: string) => {
      if (!authToken) {
        return null
      }
      setError(null)
      try {
        const updated = await client.closeOffer(offreId, authToken)
        setOffers((previous) =>
          previous.map((offer) => (offer.offre_id === offreId ? updated : offer)),
        )
        return updated
      } catch (caught) {
        setError(getErrorMessage(caught))
        return null
      }
    },
    [authToken, client],
  )

  const listSubmissions = useCallback(
    async (offreId: string) => {
      if (!authToken) {
        return []
      }
      try {
        return await client.listOfferSubmissions(offreId, authToken)
      } catch (caught) {
        setError(getErrorMessage(caught))
        return []
      }
    },
    [authToken, client],
  )

  const listDocuments = useCallback(
    async (offreId: string) => {
      if (!authToken) {
        return []
      }
      try {
        return await client.listOfferDocuments(offreId, authToken)
      } catch (caught) {
        setError(getErrorMessage(caught))
        return []
      }
    },
    [authToken, client],
  )

  const createSubmission = useCallback(
    async (offreId: string, payload: CreateSubmissionInput) => {
      if (!authToken) {
        return null
      }
      setError(null)
      try {
        const created = await client.createSubmission(offreId, payload, authToken)
        setMarketplace((previous) =>
          previous.map((offer) =>
            offer.offre_id === offreId
              ? {
                  ...offer,
                  submissions_count: (offer.submissions_count ?? 0) + 1,
                }
              : offer,
          ),
        )
        return created
      } catch (caught) {
        setError(getErrorMessage(caught))
        return null
      }
    },
    [authToken, client],
  )

  useEffect(() => {
    void refreshOffers()
    void refreshMarketplace()
    void refreshSentSubmissions()
  }, [refreshOffers, refreshMarketplace, refreshSentSubmissions])

  return {
    offers,
    marketplace,
    sentSubmissions,
    offersPending,
    marketplacePending,
    sentSubmissionsPending,
    error,
    refreshOffers,
    refreshMarketplace,
    refreshSentSubmissions,
    publishOffer,
    closeOffer,
    listSubmissions,
    listDocuments,
    createSubmission,
    updateSubmissionStatus,
  }
}
