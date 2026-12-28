import { useState } from 'react'
import { CalendarClock, CheckCircle2, FileText, Megaphone } from 'lucide-react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { EmptyState } from '@/components/shared'

/** Render an ISO date (yyyy-mm-dd) as French dd/mm/yyyy, independent of the OS locale. */
function formatFrDate(isoDate: string): string {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(isoDate.trim())
  if (!match) return isoDate
  const [, year, month, day] = match
  return `${day}/${month}/${year}`
}

/**
 * Focused publication-assist flow (Phase C), rendered inside the operational
 * chat drawer when publication mode is active. Publication stays UI-driven and
 * pragmatic: ask the deadline, PROPOSE an optional RFP (never force it), and only
 * collect RFP-specific fields once the user opts in. Declining the RFP still
 * publishes. No NDA / public bilateral artifact is generated here.
 */
export function PublicationAssist(props: {
  offreId: string | null
  offerLabel: string | null
  ownerEmail?: string
  onPublish: (deadline: string | null) => Promise<boolean>
  onGenerateRfp: (fields: Record<string, unknown>) => Promise<boolean> | void
  onExit: () => void
}) {
  const [step, setStep] = useState<'choice' | 'rfp' | 'done'>('choice')
  const [deadline, setDeadline] = useState('')
  const [rfpObjet, setRfpObjet] = useState('')
  const [rfpBudget, setRfpBudget] = useState('')
  const [rfpCriteres, setRfpCriteres] = useState('')
  const [rfpDocuments, setRfpDocuments] = useState('')
  const [pending, setPending] = useState(false)

  const splitList = (value: string): string[] =>
    value
      .split(/[\n,;]/)
      .map((item) => item.trim())
      .filter(Boolean)

  if (!props.offreId) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <EmptyState
          icon={<Megaphone className="size-6" />}
          title="Aucune offre selectionnee"
          body="Ouvrez une offre depuis Mes offres ou Soumissions pour lancer sa publication."
        />
      </div>
    )
  }

  const cleanedDeadline = deadline.trim() || null

  const publishWithoutRfp = async () => {
    setPending(true)
    const ok = await props.onPublish(cleanedDeadline)
    setPending(false)
    if (ok) {
      toast.success('Offre publiee', {
        description: cleanedDeadline ? `Echeance ${cleanedDeadline}.` : 'Sans echeance.',
      })
      setStep('done')
    } else {
      toast.error('Publication impossible', { description: 'Reessayez dans un instant.' })
    }
  }

  const publishWithRfp = async () => {
    setPending(true)
    const ok = await props.onPublish(cleanedDeadline)
    setPending(false)
    if (!ok) {
      toast.error('Publication impossible', { description: 'Reessayez dans un instant.' })
      return
    }
    // Handoff fix: seed the RFP publication fields collected here directly into the
    // operational dialogue state (canonical field keys), then trigger the RFP. The
    // required slots are pre-filled, so the doc-gen flow runs in one shot instead
    // of re-asking the deadline / looping. submission_channel and the contact
    // default silently (operational fields the owner should not have to type).
    const objet = rfpObjet.trim()
    const budget = rfpBudget.trim()
    const summary = [objet, budget ? `Budget indicatif : ${budget}` : '']
      .filter(Boolean)
      .join(' — ')
    const criteres = splitList(rfpCriteres)
    const fields: Record<string, unknown> = {
      ...(cleanedDeadline ? { submission_deadline: cleanedDeadline } : {}),
      public_opportunity_summary:
        summary || `Recherche de partenaire (${props.offerLabel ?? 'offre'}).`,
      required_candidate_documents: splitList(rfpDocuments),
      evaluation_criteria: criteres,
      eligibility_criteria_required: criteres,
      submission_channel: 'Plateforme Partenariat Intelligent',
      contact_email_or_point: (props.ownerEmail ?? '').trim() || 'Via la plateforme',
    }
    // Exit FIRST (unmounts this panel) then fire-and-forget; operationalPending
    // drives the chat spinner, so no state is set on an unmounted component.
    props.onExit()
    void props.onGenerateRfp(fields)
    toast.success('Offre publiee — generation du RFP', {
      description: 'Le RFP est genere dans la conversation et joint a l\'offre.',
    })
  }

  if (step === 'done') {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-4 p-6 text-center">
        <div className="bg-success/12 text-success flex size-12 items-center justify-center rounded-2xl">
          <CheckCircle2 className="size-6" />
        </div>
        <div>
          <h3 className="text-sm font-semibold">Publication terminee</h3>
          <p className="text-muted-foreground mt-1 text-sm">
            L'offre est visible dans le marche. Vous pouvez poursuivre la conversation.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={props.onExit}>
          Revenir a la conversation
        </Button>
      </div>
    )
  }

  return (
    <div className="flex h-full flex-col gap-5 overflow-y-auto p-5">
      <div className="border-primary/30 bg-primary/[0.04] rounded-xl border p-3">
        <p className="text-primary flex items-center gap-2 text-xs font-semibold tracking-wide uppercase">
          <Megaphone className="size-4" />
          Mode publication
        </p>
        <p className="text-muted-foreground mt-1 text-sm">
          {props.offerLabel ?? 'Offre selectionnee'}
        </p>
      </div>

      <div className="space-y-2">
        <Label htmlFor="pub-deadline" className="flex items-center gap-1.5">
          <CalendarClock className="text-muted-foreground size-3.5" />
          Echeance de candidature (optionnelle)
        </Label>
        <Input
          id="pub-deadline"
          type="date"
          lang="fr-FR"
          value={deadline}
          onChange={(event) => setDeadline(event.target.value)}
        />
        {deadline ? (
          <p className="text-muted-foreground text-xs">
            Echeance : {formatFrDate(deadline)}
          </p>
        ) : null}
      </div>

      {step === 'choice' ? (
        <div className="space-y-3">
          <p className="text-sm font-medium">Souhaitez-vous joindre un appel d'offres (RFP) ?</p>
          <p className="text-muted-foreground text-xs leading-relaxed">
            Le RFP est optionnel. Vous pouvez publier immediatement, ou preparer un RFP
            pour cadrer les candidatures.
          </p>
          <div className="flex flex-col gap-2">
            <Button disabled={pending} onClick={() => void publishWithoutRfp()}>
              Publier sans RFP
            </Button>
            <Button
              variant="outline"
              disabled={pending}
              onClick={() => setStep('rfp')}
            >
              <FileText className="size-4" />
              Preparer un RFP
            </Button>
            <Button variant="ghost" size="sm" disabled={pending} onClick={props.onExit}>
              Annuler
            </Button>
          </div>
        </div>
      ) : (
        <div className="space-y-3">
          <p className="text-sm font-medium">Champs du RFP</p>
          <div className="space-y-2">
            <Label htmlFor="rfp-objet">Objet de l'appel d'offres</Label>
            <Input
              id="rfp-objet"
              value={rfpObjet}
              onChange={(event) => setRfpObjet(event.target.value)}
              placeholder="Distribution regionale, sous-traitance..."
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="rfp-budget">Budget indicatif</Label>
            <Input
              id="rfp-budget"
              value={rfpBudget}
              onChange={(event) => setRfpBudget(event.target.value)}
              placeholder="Ex: 1 500 000 MAD"
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="rfp-criteres">Criteres de selection</Label>
            <Textarea
              id="rfp-criteres"
              rows={2}
              value={rfpCriteres}
              onChange={(event) => setRfpCriteres(event.target.value)}
              placeholder="Une par ligne : presence locale, capacite avant-vente..."
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="rfp-documents">Documents obligatoires des candidats</Label>
            <Textarea
              id="rfp-documents"
              rows={2}
              value={rfpDocuments}
              onChange={(event) => setRfpDocuments(event.target.value)}
              placeholder="Un par ligne : RC, statuts, references clients..."
            />
          </div>
          <p className="text-muted-foreground text-xs leading-relaxed">
            L'echeance saisie plus haut et ces champs sont repris automatiquement
            dans le RFP ; ils ne seront pas redemandes.
          </p>
          <div className="flex flex-col gap-2">
            <Button disabled={pending} onClick={() => void publishWithRfp()}>
              Publier avec RFP
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={pending}
              onClick={() => setStep('choice')}
            >
              Retour
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}
