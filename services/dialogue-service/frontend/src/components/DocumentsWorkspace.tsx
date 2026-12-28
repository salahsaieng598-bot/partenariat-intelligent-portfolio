import { useState } from 'react'
import { Download, FileText } from 'lucide-react'
import { toast } from 'sonner'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { DefinitionList, EmptyState, SectionCard } from '@/components/shared'
import { FastApiClient } from '@/lib/api'
import type { DocgenResult } from '@/types/api'

export function DocumentsWorkspace(props: {
  result: DocgenResult | null
  context: Record<string, unknown> | null
  authToken?: string | null
}) {
  const [isDownloading, setIsDownloading] = useState(false)

  if (!props.result && !props.context) {
    return (
      <SectionCard
        title="Workspace documentaire"
        subtitle="Les documents generes vivent ici plutot que dans le transcript de conversation."
      >
        <EmptyState
          icon={<FileText className="size-6" />}
          title="Aucun document disponible"
          body="Declenchez d'abord une generation depuis l'Assistant Offre. Cet espace affichera ensuite le document, son contexte et ses metadonnees."
        />
      </SectionCard>
    )
  }

  if (!props.result) {
    return (
      <SectionCard
        title="Document en preparation"
        subtitle="Le backend a assemble le contexte documentaire, mais le rendu final n'est pas encore revenu."
      >
        <div className="space-y-4">
          <EmptyState
            title="Generation aval en attente"
            body="Le workflow documentaire est bien separe du chat. Si DocGen n'est pas disponible localement, ce workspace conserve quand meme le contexte pret a etre envoye."
          />
          <div className="border-border bg-background/40 rounded-lg border p-4">
            <h3 className="text-muted-foreground mb-3 text-xs font-semibold tracking-wide uppercase">
              Contexte assemble
            </h3>
            <DefinitionList
              items={[
                {
                  label: 'Type de document',
                  value: String(props.context?.doc_type ?? '-'),
                },
                { label: 'Mode', value: String(props.context?.mode ?? '-') },
                {
                  label: 'Entreprise A',
                  value:
                    nestedContextValue(props.context, 'context.entreprise_a') ||
                    '-',
                },
                {
                  label: 'Zone',
                  value: nestedContextValue(props.context, 'context.zone') || '-',
                },
                {
                  label: 'Partenariat',
                  value:
                    nestedContextValue(
                      props.context,
                      'context.type_partenariat',
                    ) || '-',
                },
                {
                  label: 'Objet',
                  value:
                    nestedContextValue(props.context, 'context.description') ||
                    '-',
                },
              ]}
            />
          </div>
        </div>
      </SectionCard>
    )
  }

  const docType = String(props.result.doc_type || 'DOC').toUpperCase()
  const documentBody = String(props.result.document || '').trim()
  const metadata = props.result.metadata ?? {}
  const documentContext = extractDocumentContext(props.context)

  async function handleDownloadClick(): Promise<void> {
    if (!documentBody) {
      toast.error('Le document est vide et ne peut pas etre exporte en PDF.')
      return
    }

    setIsDownloading(true)
    try {
      const client = new FastApiClient()
      const { blob, filename } = await client.downloadDocumentPdf({
        doc_type: docType,
        document: documentBody,
        metadata,
        context: documentContext,
      }, props.authToken)
      triggerBlobDownload(blob, filename)
      toast.success('Le PDF a ete prepare pour telechargement.')
    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : "Le telechargement PDF a echoue."
      toast.error(message)
    } finally {
      setIsDownloading(false)
    }
  }

  return (
    <div className="space-y-4">
      <SectionCard
        title="Artefact genere"
        subtitle="Un espace de lecture, de revue et de restitution, distinct du pilotage conversationnel."
        actions={
          <Button disabled={isDownloading} onClick={() => void handleDownloadClick()}>
            <Download className="size-4" />
            {isDownloading ? 'Preparation du PDF...' : 'Telecharger'}
          </Button>
        }
      >
        <div className="mb-4 flex flex-wrap gap-2">
          <Badge>{docType}</Badge>
          <Badge variant="muted" className="font-mono">
            Clauses {props.result.clauses_used ?? 0}
          </Badge>
          <Badge variant="muted" className="font-mono">
            Modele {String(metadata.llm_model ?? '-')}
          </Badge>
        </div>
        <div className="border-border bg-background/60 max-h-[34rem] overflow-y-auto rounded-lg border p-6 text-sm leading-7 whitespace-pre-wrap">
          {documentBody || 'Le backend a renvoye un document vide.'}
        </div>
      </SectionCard>

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard
          title="Contexte de generation"
          subtitle="Lecture rapide des informations qui ont mene a la generation."
        >
          <DefinitionList
            items={[
              {
                label: 'Offre',
                value: String(
                  props.context?.offre_id ?? props.result.offre_id ?? '-',
                ),
              },
              {
                label: 'Entreprise A',
                value:
                  nestedContextValue(props.context, 'context.entreprise_a') ||
                  '-',
              },
              {
                label: 'Entreprise B',
                value:
                  nestedContextValue(props.context, 'context.entreprise_b') ||
                  '-',
              },
              {
                label: 'Zone',
                value: nestedContextValue(props.context, 'context.zone') || '-',
              },
              {
                label: 'Type de partenariat',
                value:
                  nestedContextValue(props.context, 'context.type_partenariat') ||
                  '-',
              },
              {
                label: 'Confidentialite',
                value:
                  nestedContextValue(props.context, 'context.confidentialite') ||
                  '-',
              },
            ]}
          />
        </SectionCard>

        <SectionCard
          title="Champs documentaires"
          subtitle="Prepare la transition vers des workflows de publication plus riches."
        >
          <DefinitionList
            items={[
              { label: 'Type demande', value: docType },
              { label: 'Mode', value: String(props.context?.mode ?? '-') },
              {
                label: 'Prompt compact',
                value:
                  nestedContextValue(props.context, 'context.description') ||
                  'Contexte non fourni',
              },
            ]}
          />
        </SectionCard>
      </div>
    </div>
  )
}

function nestedContextValue(
  source: Record<string, unknown> | null,
  path: string,
): string {
  if (!source) {
    return ''
  }
  const segments = path.split('.')
  let current: unknown = source
  for (const segment of segments) {
    if (!current || typeof current !== 'object') {
      return ''
    }
    current = (current as Record<string, unknown>)[segment]
  }
  return typeof current === 'string' ? current : ''
}

function extractDocumentContext(
  source: Record<string, unknown> | null,
): Record<string, unknown> {
  if (!source) {
    return {}
  }

  const nestedContext = source.context
  if (nestedContext && typeof nestedContext === 'object') {
    return nestedContext as Record<string, unknown>
  }

  return source
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  URL.revokeObjectURL(url)
}
