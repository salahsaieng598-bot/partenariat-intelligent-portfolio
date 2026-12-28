import { useLocation } from 'react-router-dom'
import { Compass, Layers, MessageSquare, ScrollText, X } from 'lucide-react'

import { ChatWorkspace } from '@/components/ChatWorkspace'
import { PublicationAssist } from '@/components/PublicationAssist'
import { EmptyState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'
import type { ChatMode, PlatformState } from '@/hooks/usePlatformState'

const ADVISORY_QUICK_ACTIONS: ReadonlyArray<{ label: string; prompt: string }> = [
  {
    label: 'Distributeur vs sous-traitant ?',
    prompt: 'Quelle difference entre distributeur et sous-traitant ?',
  },
  { label: 'NDA avant LOI ?', prompt: 'Faut-il un NDA avant une LOI ?' },
  {
    label: 'Exclusivite territoriale',
    prompt: 'Quand utiliser une exclusivite territoriale ?',
  },
]

const OPERATIONAL_ACTION_PROMPTS: Record<string, string> = {
  launch_matching: 'lancer la recherche',
  generate_doc: 'generer un document',
  modify_offer: "modifier l'offre",
}

const OPERATIONAL_ACTION_LABELS: Record<string, string> = {
  launch_matching: 'Lancer le matching',
  generate_doc: 'Generer un document',
  modify_offer: "Modifier l'offre",
}

// Routes where building a brand-new operational offer (no offre_id yet) is the
// intended surface. Elsewhere, operational mode without a bound offer shows an
// explicit empty state instead of silently starting a thread.
const CONSTRUCTION_PREFIX = '/offre'
const ADVISORY_PREFIX = '/conseil'
const OFFER_CONTEXT_PREFIXES = [
  '/offre',
  '/mes-offres',
  '/soumissions',
  '/documents',
  '/matching',
  '/marche',
]

export function ChatDock(props: { platform: PlatformState }) {
  const { platform } = props
  const location = useLocation()
  const pathname = location.pathname

  if (/^\/mes-offres\/[^/]+\/gerer\/?$/.test(pathname)) {
    return null
  }

  const isAdvisoryRoute = pathname.startsWith(ADVISORY_PREFIX)
  const isConstructionRoute = pathname.startsWith(CONSTRUCTION_PREFIX)
  const isOfferContext = OFFER_CONTEXT_PREFIXES.some((prefix) =>
    pathname.startsWith(prefix),
  )
  const isAdvisoryDock = platform.chat.mode === 'advisory'

  const handleLaunch = () => {
    if (platform.chat.open) {
      platform.closeChat()
      return
    }
    // Contextual default: advisory on Conseil/generic, operational in offer context.
    if (isAdvisoryRoute || !isOfferContext) {
      platform.openAdvisoryChat()
    } else {
      platform.openOperationalChat()
    }
  }

  return (
    <>
      <button
        type="button"
        onClick={handleLaunch}
        aria-label={platform.chat.open ? 'Fermer la conversation' : 'Ouvrir la conversation'}
        className="bg-primary text-primary-foreground hover:bg-primary/90 fixed right-5 bottom-5 z-40 flex size-13 items-center justify-center rounded-full shadow-lg ring-1 ring-black/5 transition-transform hover:scale-105 [&_svg]:size-6"
      >
        {platform.chat.open ? <X /> : <MessageSquare />}
      </button>

      {platform.chat.open ? (
        <div className="fixed inset-0 z-50">
          <div
            className="bg-foreground/30 absolute inset-0"
            onClick={platform.closeChat}
            aria-hidden
          />
          <aside
            role="dialog"
            aria-label="Conversation"
            className={cn(
              'border-border bg-card absolute top-0 right-0 flex h-full w-full flex-col border-l shadow-2xl',
              isAdvisoryDock ? 'max-w-2xl' : 'max-w-md',
            )}
          >
            <DockHeader
              mode={platform.chat.mode}
              publication={platform.chat.publication}
              offerLabel={platform.chat.offerLabel}
              onClose={platform.closeChat}
            />
            <div className="flex min-h-0 flex-1 flex-col">
              <DockBody
                platform={platform}
                allowConstruction={isConstructionRoute}
              />
            </div>
          </aside>
        </div>
      ) : null}
    </>
  )
}

function DockHeader(props: {
  mode: ChatMode
  publication: boolean
  offerLabel: string | null
  onClose: () => void
}) {
  const isAdvisory = props.mode === 'advisory'
  return (
    <header className="flex items-center justify-between gap-3 border-b px-4 py-3">
      <div className="flex min-w-0 items-center gap-3">
        <div
          className={cn(
            'flex size-9 shrink-0 items-center justify-center rounded-lg',
            isAdvisory ? 'bg-success/12 text-success' : 'bg-primary/10 text-primary',
          )}
        >
          {isAdvisory ? <Compass className="size-5" /> : <ScrollText className="size-5" />}
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="truncate text-sm font-semibold">
              {isAdvisory ? 'Assistant Conseil' : 'Assistant Offre'}
            </h2>
            {props.publication ? (
              <Badge variant="default" className="shrink-0">
                Publication
              </Badge>
            ) : null}
          </div>
          <p className="text-muted-foreground truncate text-xs">
            {isAdvisory
              ? 'Mode conseil - lecture seule'
              : props.offerLabel
                ? `Mode operationnel - ${props.offerLabel}`
                : 'Mode operationnel'}
          </p>
        </div>
      </div>
      <Button variant="ghost" size="icon" onClick={props.onClose} aria-label="Fermer">
        <X className="size-4" />
      </Button>
    </header>
  )
}

function DockBody(props: { platform: PlatformState; allowConstruction: boolean }) {
  const { platform } = props

  if (platform.chat.mode === 'advisory') {
    return (
      <ChatWorkspace
        className="h-full rounded-none border-0 shadow-none"
        panelTitle="Conversation conseil"
        panelSubtitle="Questions juridiques et business, sans mutation de l'offre."
        messages={platform.advisory.history}
        pending={platform.ui.advisoryPending}
        error={platform.ui.advisoryError}
        placeholder="Posez une question juridique, contractuelle ou metier..."
        submitLabel="Envoyer"
        onSubmit={platform.sendAdvisoryMessage}
        quickActions={ADVISORY_QUICK_ACTIONS.map((action) => ({ ...action }))}
      />
    )
  }

  // Operational mode is auth + owner-scoped.
  if (!platform.isAuthenticated) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <EmptyState
          icon={<ScrollText className="size-6" />}
          title="Connexion requise"
          body="Connectez-vous pour ouvrir la conversation operationnelle d'une offre."
        />
      </div>
    )
  }

  if (platform.chat.publication) {
    return (
      <PublicationAssist
        offreId={platform.operational.offreId}
        offerLabel={platform.chat.offerLabel}
        ownerEmail={platform.auth.user?.email ?? ''}
        onPublish={(deadline) =>
          platform.publishCurrentOffer(
            String(platform.operational.offreId ?? ''),
            deadline,
          )
        }
        onGenerateRfp={platform.generateRfpFromPublication}
        onExit={() => platform.setPublicationMode(false)}
      />
    )
  }

  // 1 operational thread = 1 offer. With no bound offer and outside the offer
  // construction surface, show an explicit empty state (never silently start one).
  const hasBoundOffer = Boolean(platform.operational.offreId)
  if (!hasBoundOffer && !props.allowConstruction) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <EmptyState
          icon={<Layers className="size-6" />}
          title="Aucune offre ouverte"
          body="Ouvrez une offre depuis Mes offres ou Soumissions pour afficher sa conversation operationnelle, ou allez sur Assistant Offre pour en construire une nouvelle."
        />
      </div>
    )
  }

  const suggestedActions = (platform.operational.latestResponse?.suggested_actions ?? []).map(
    (action) => ({
      label: OPERATIONAL_ACTION_LABELS[action] ?? action,
      prompt: OPERATIONAL_ACTION_PROMPTS[action] ?? action,
    }),
  )

  return (
    <ChatWorkspace
      className="h-full rounded-none border-0 shadow-none"
      panelTitle="Conversation operationnelle"
      panelSubtitle={
        platform.chat.offerLabel
          ? `Offre: ${platform.chat.offerLabel}`
          : "Construction d'une nouvelle offre"
      }
      messages={platform.operational.history}
      pending={platform.ui.operationalPending}
      error={platform.ui.operationalError}
      placeholder="Decrivez l'offre, confirmez la revue ou demandez une action..."
      submitLabel="Piloter"
      onSubmit={platform.sendOperationalMessage}
      quickActions={suggestedActions}
    />
  )
}
