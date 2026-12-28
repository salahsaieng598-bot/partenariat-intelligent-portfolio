import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  ArrowLeft,
  Building2,
  CalendarDays,
  CheckCircle2,
  Circle,
  FileText,
  Paperclip,
  Send,
} from 'lucide-react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import {
  EmptyState,
  InitialsAvatar,
  PageHeader,
  SectionCard,
  SignalChip,
  StatusBadge,
} from '@/components/shared'
import { FastApiClient } from '@/lib/api'
import type {
  BusinessOffer,
  CreateSubmissionInput,
  SubmissionAttachment,
} from '@/types/api'

import { buildSubmissionPieces, valueOrDash } from './marketplace-shared'

export function MarketplaceApplyPage(props: {
  authToken: string | null
  accountName?: string | null
  accountEmail?: string | null
}) {
  const navigate = useNavigate()
  const { offreId = '' } = useParams()
  const client = useMemo(() => new FastApiClient(), [])
  const [offer, setOffer] = useState<BusinessOffer | null>(null)
  const [pending, setPending] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [motivation, setMotivation] = useState('')
  const [budget, setBudget] = useState('')
  const [certifications, setCertifications] = useState('')
  const [referencesText, setReferencesText] = useState('')
  const [contactName, setContactName] = useState(props.accountName ?? '')
  const [contactEmail, setContactEmail] = useState(props.accountEmail ?? '')
  const [contactPhone, setContactPhone] = useState('')
  const [attachments, setAttachments] = useState<SubmissionAttachment[]>([])

  useEffect(() => {
    const load = async () => {
      if (!offreId) {
        setError('Offre introuvable.')
        setPending(false)
        return
      }
      setPending(true)
      setError(null)
      try {
        setOffer(await client.getMarketplaceOfferDetail(offreId, props.authToken))
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : 'Chargement impossible.')
        setOffer(null)
      } finally {
        setPending(false)
      }
    }

    void load()
  }, [client, offreId, props.authToken])

  // Attachments are keyed by the expected-piece LABEL so the owner-side review
  // shows exactly which requested document each uploaded file answers.
  const handleFilesForPiece = async (pieceLabel: string, fileList: FileList | null) => {
    const picked = fileList ? Array.from(fileList) : []
    const encodedFiles = await Promise.all(
      picked.map(async (file) => ({
        category: pieceLabel,
        name: file.name,
        size: file.size,
        content_type: file.type || null,
        content_base64: await readFileAsBase64(file),
      })),
    )
    setAttachments((previous) => {
      const others = previous.filter((item) => item.category !== pieceLabel)
      return [...others, ...encodedFiles]
    })
  }

  const handleApply = async () => {
    if (!offer) return
    setSubmitting(true)
    setError(null)

    const certificationList = certifications
      .split(',')
      .map((item) => item.trim())
      .filter(Boolean)

    const payload: CreateSubmissionInput = {
      motivation: motivation.trim(),
      proposed_budget_text: budget.trim() || undefined,
      certifications: certificationList,
      declared_items: certificationList,
      references_text: referencesText.trim() || undefined,
      contact_name: contactName.trim() || undefined,
      contact_email: contactEmail.trim() || undefined,
      contact_phone: contactPhone.trim() || undefined,
      attachments,
    }

    try {
      const created = await client.createSubmission(offer.offre_id, payload, props.authToken)
      toast.success('Candidature envoyee', {
        description: `Dossier ${created.completeness_status} · risque ${created.risk_level ?? 'low'}.`,
      })
      navigate('/marche')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Envoi impossible.')
      toast.error('Echec de la candidature', {
        description:
          caught instanceof Error ? caught.message : 'Reessayez dans un instant.',
      })
    } finally {
      setSubmitting(false)
    }
  }

  if (pending) {
    return (
      <SectionCard title="Postulation" subtitle="Chargement du formulaire de candidature.">
        <p className="text-muted-foreground text-sm">Chargement de l'offre...</p>
      </SectionCard>
    )
  }

  if (!offer) {
    return (
      <SectionCard title="Postulation" subtitle="Candidater a une offre publiee.">
        <EmptyState
          icon={<FileText className="size-6" />}
          title="Offre indisponible"
          body={error ?? "L'offre n'est plus disponible pour candidature."}
          action={
            <Button asChild variant="outline">
              <Link to="/marche">Retour au marche</Link>
            </Button>
          }
        />
      </SectionCard>
    )
  }

  const pieces = buildSubmissionPieces(offer)
  const providedPieces = pieces.filter((piece) =>
    attachments.some((item) => item.category === piece.label),
  )
  const missingPieces = pieces.filter(
    (piece) => !attachments.some((item) => item.category === piece.label),
  )

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Postulation"
        title={`Candidater - ${offer.title}`}
        description="Dossier structure : pieces attendues, champs explicites et completude en direct avant l'envoi."
        lead={<InitialsAvatar name={offer.requester_enterprise_name || offer.title} size="lg" />}
        aside={<StatusBadge tone="accent">Soumission structuree</StatusBadge>}
        highlights={[
          { label: 'Entreprise emettrice', value: offer.requester_enterprise_name || '-' },
          { label: 'Zone cible', value: valueOrDash(offer.target_zone) },
          { label: 'Echeance', value: valueOrDash(offer.submission_deadline) },
        ]}
      />

      <div className="grid gap-5 xl:grid-cols-[minmax(0,0.95fr)_minmax(0,1.2fr)]">
        <div className="space-y-5">
          <SectionCard
            title="Offre visee"
            subtitle="Contexte public resume avant envoi de la candidature."
            actions={
              <Button asChild variant="outline" size="sm">
                <Link to={`/marche/offres/${encodeURIComponent(offer.offre_id)}`}>
                  <ArrowLeft className="size-4" />
                  Retour a l'annonce
                </Link>
              </Button>
            }
          >
            <div className="space-y-4">
              <p className="text-sm leading-relaxed">
                {offer.summary || 'Resume non disponible.'}
              </p>
              <div className="flex flex-wrap gap-2">
                {offer.partner_type ? (
                  <SignalChip label={offer.partner_type} tone="accent" />
                ) : null}
                {offer.target_zone ? <SignalChip label={offer.target_zone} /> : null}
                {offer.has_public_rfp ? (
                  <SignalChip
                    tone="success"
                    icon={<FileText />}
                    label="RFP public disponible"
                  />
                ) : null}
                {offer.submission_deadline ? (
                  <SignalChip
                    tone="warning"
                    icon={<CalendarDays />}
                    label={`Echeance ${offer.submission_deadline}`}
                  />
                ) : null}
              </div>
            </div>
          </SectionCard>

          <SectionCard
            title="Pieces attendues"
            subtitle={
              offer.has_public_rfp && offer.rfp_required_documents?.length
                ? 'Liste extraite du RFP public de cette offre : chaque piece correspond a un depot ci-contre.'
                : offer.has_public_rfp
                  ? 'Le RFP ne detaille pas de liste specifique : le jeu standard s\'applique.'
                  : 'Sans RFP, le dossier standard reste demande pour une candidature exploitable.'
            }
            actions={
              <StatusBadge tone={missingPieces.length === 0 ? 'success' : 'neutral'}>
                {providedPieces.length}/{pieces.length} pieces fournies
              </StatusBadge>
            }
          >
            <ul className="grid gap-2 text-sm">
              {pieces.map((piece) => {
                const provided = providedPieces.some((item) => item.key === piece.key)
                return (
                  <li
                    key={piece.key}
                    className={`flex items-center gap-2 rounded-lg border p-3 ${
                      provided
                        ? 'border-success/40 bg-success/5'
                        : 'border-border'
                    }`}
                  >
                    {provided ? (
                      <CheckCircle2 className="text-success size-4 shrink-0" />
                    ) : (
                      <Circle className="text-muted-foreground size-4 shrink-0" />
                    )}
                    <span>{piece.label}</span>
                  </li>
                )
              })}
            </ul>
            {missingPieces.length ? (
              <p className="text-muted-foreground mt-3 text-xs leading-relaxed">
                Manquantes : {missingPieces.map((piece) => piece.label).join(' · ')}
              </p>
            ) : (
              <p className="text-success mt-3 text-xs font-medium">
                Toutes les pieces attendues sont fournies.
              </p>
            )}
          </SectionCard>
        </div>

        <SectionCard
          title="Formulaire de candidature"
          subtitle="Le compte connecte porte automatiquement l'identite de l'entreprise candidate."
        >
          <div className="space-y-5">
            <div className="border-border bg-background/40 rounded-xl border p-4">
              <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                Entreprise candidate
              </p>
              <p className="mt-2 flex items-center gap-2 text-sm font-medium">
                <Building2 className="size-4" />
                {props.accountName || 'Entreprise connectee'}
              </p>
              <p className="text-muted-foreground mt-1 text-xs leading-relaxed">
                La soumission reste rattachee automatiquement a l'entreprise du compte
                connecte.
              </p>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="motivation">Motivation</Label>
              <Textarea
                id="motivation"
                rows={4}
                placeholder="Expliquez pourquoi votre entreprise est pertinente pour cette offre..."
                value={motivation}
                onChange={(event) => setMotivation(event.target.value)}
              />
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="budget">Proposition budgetaire / commerciale</Label>
                <Input
                  id="budget"
                  placeholder="Ex: 11 000 000 MAD"
                  value={budget}
                  onChange={(event) => setBudget(event.target.value)}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="certifications">Certifications declarees</Label>
                <Input
                  id="certifications"
                  placeholder="ISO 9001, ISO 14001"
                  value={certifications}
                  onChange={(event) => setCertifications(event.target.value)}
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="references">References / experiences similaires</Label>
              <Textarea
                id="references"
                rows={3}
                placeholder="Clients, projets comparables, perimetre geographique, support assure..."
                value={referencesText}
                onChange={(event) => setReferencesText(event.target.value)}
              />
            </div>

            <div className="space-y-3">
              <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                Contact de soumission
              </p>
              <div className="grid gap-4 sm:grid-cols-3">
                <div className="space-y-1.5">
                  <Label htmlFor="contact-name">Personne</Label>
                  <Input
                    id="contact-name"
                    placeholder="Nom du contact"
                    value={contactName}
                    onChange={(event) => setContactName(event.target.value)}
                  />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="contact-email">Email</Label>
                  <Input
                    id="contact-email"
                    type="email"
                    placeholder="contact@entreprise.ma"
                    value={contactEmail}
                    onChange={(event) => setContactEmail(event.target.value)}
                  />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="contact-phone">Telephone</Label>
                  <Input
                    id="contact-phone"
                    placeholder="+212 6 00 00 00 00"
                    value={contactPhone}
                    onChange={(event) => setContactPhone(event.target.value)}
                  />
                </div>
              </div>
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                  Depot des pieces
                </p>
                <span className="text-muted-foreground text-xs tabular-nums">
                  {providedPieces.length}/{pieces.length} pieces fournies
                </span>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                {pieces.map((piece) => {
                  const files = attachments.filter((item) => item.category === piece.label)
                  return (
                    <div
                      key={piece.key}
                      className={`rounded-lg border p-3 ${
                        files.length
                          ? 'border-success/40 bg-success/5'
                          : 'border-border bg-background/40'
                      }`}
                    >
                      <Label
                        htmlFor={`attach-${piece.key}`}
                        className="flex items-center gap-1.5 text-xs font-medium"
                      >
                        <Paperclip className="size-3.5" />
                        {piece.label}
                      </Label>
                      <input
                        id={`attach-${piece.key}`}
                        type="file"
                        multiple
                        className="text-muted-foreground file:text-foreground mt-2 block w-full text-xs file:mr-3 file:rounded-md file:border file:border-border file:bg-background file:px-2 file:py-1 file:text-xs"
                        onChange={(event) =>
                          void handleFilesForPiece(piece.label, event.target.files)
                        }
                      />
                      {files.length ? (
                        <ul className="text-muted-foreground mt-2 space-y-0.5 text-[0.7rem]">
                          {files.map((file) => (
                            <li key={`${piece.key}-${file.name}`} className="truncate">
                              {file.name}
                            </li>
                          ))}
                        </ul>
                      ) : null}
                    </div>
                  )
                })}
              </div>
              <p className="text-muted-foreground text-[0.7rem] leading-relaxed">
                Les fichiers sont transmis au proprietaire avec leur categorie, leur
                nom et un lien de telechargement dans le dossier de candidature.
              </p>
            </div>

            {error ? (
              <div className="border-destructive/30 bg-destructive/5 rounded-xl border px-4 py-3 text-sm">
                {error}
              </div>
            ) : null}

            <div className="flex flex-wrap items-center justify-end gap-3">
              <Button asChild variant="ghost">
                <Link to={`/marche/offres/${encodeURIComponent(offer.offre_id)}`}>
                  Annuler
                </Link>
              </Button>
              <Button
                disabled={submitting || motivation.trim().length === 0}
                onClick={() => void handleApply()}
              >
                <Send className="size-4" />
                Envoyer la candidature
              </Button>
            </div>
          </div>
        </SectionCard>
      </div>
    </div>
  )
}

function readFileAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(reader.error ?? new Error('Lecture du fichier impossible.'))
    reader.onload = () => {
      const result = String(reader.result ?? '')
      const [, base64 = ''] = result.split(',', 2)
      resolve(base64)
    }
    reader.readAsDataURL(file)
  })
}
