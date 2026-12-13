
import { supabase } from './supabase'

const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || '/api'
).replace(/\/+$/, '')

export type CaseState = {
  case_id: string
  case_type: string
  status: string
  user_description: string
  evidence: Record<string, unknown>[]
  timeline: Record<string, unknown>[]
  analysis: Record<string, unknown> | null
  recovery_plan: Record<string, unknown> | null
  drafts: Record<string, unknown>[]
  approval_records: Record<string, unknown>[]
  execution_records: Record<string, unknown>[]
  followups: Record<string, unknown>[]
  missing_information: string[]
  international_context: Record<string, unknown>
  language_context: Record<string, unknown>
  approval_required: boolean
  created_at: string
  updated_at: string
}

export interface CaseSummary {
  case_id: string
  status: string
  version: number
  created_at: string
  updated_at: string
}

export interface RecoveryCase extends CaseSummary {
  user_id: string
  state: CaseState
}

export interface IntakeFailure {
  filename: string
  error_code: string
  message: string
  recoverable: boolean
}

export interface CreateCaseResponse {
  case: RecoveryCase
  intake: {
    ready_for_analysis: boolean
    successful_uploads: number
    failed_uploads: number
    duplicate_uploads: number
    failures: IntakeFailure[]
  }
}

export interface CreateCaseInput {
  description: string
  files?: File[]
  allowAiVision?: boolean
  language?: string
  countryCode?: string
  locale?: string
  timezone?: string
}

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function getAccessToken(): Promise<string> {
  const { data, error } =
    await supabase.auth.getSession()

  if (error || !data.session?.access_token) {
    throw new ApiError(
      'Please sign in to continue.',
      401
    )
  }

  return data.session.access_token
}

function getErrorMessage(status: number): string {
  switch (status) {
    case 400:
      return 'This operation could not be completed. Check your input.'
    case 401:
      return 'Your session may have expired. Please sign in again.'
    case 403:
      return 'You do not have permission to perform this action.'
    case 404:
      return 'This case could not be found.'
    case 409:
      return 'Your case has changed. Refresh and try again.'
    case 413:
      return 'The uploaded files exceed the allowed size.'
    case 422:
      return 'Please check the information you entered.'
    case 429:
      return 'Too many requests. Please try again later.'
    case 503:
      return 'The service is temporarily unavailable.'
    default:
      return 'Something went wrong. Please try again.'
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  timeoutMs = 30000
): Promise<T> {
  const token = await getAccessToken()

  const headers = new Headers(options.headers)

  headers.set('Authorization', `Bearer ${token}`)
  headers.set('Accept', 'application/json')

  if (
    options.body &&
    !(options.body instanceof FormData)
  ) {
    headers.set(
      'Content-Type',
      'application/json'
    )
  }

  const controller = new AbortController()

  const timeout = window.setTimeout(
    () => controller.abort(),
    timeoutMs
  )

  try {
    const response = await fetch(
      `${API_BASE}${path}`,
      {
        ...options,
        headers,
        signal: controller.signal,
        cache: 'no-store',
        redirect: 'error',
      }
    )

    if (!response.ok) {
      throw new ApiError(
        getErrorMessage(response.status),
        response.status
      )
    }

    return (await response.json()) as T
  } catch (error) {
    if (error instanceof ApiError) {
      throw error
    }

    if (
      error instanceof Error &&
      error.name === 'AbortError'
    ) {
      throw new ApiError(
        'The request timed out. Refresh your case before trying again.',
        408
      )
    }

    throw new ApiError(
      'Unable to connect to Retrivo. Check your connection.',
      0
    )
  } finally {
    window.clearTimeout(timeout)
  }
}

function casePath(caseId: string): string {
  return `/cases/${encodeURIComponent(caseId)}`
}

function post<T>(
  path: string,
  body: Record<string, unknown>,
  timeoutMs = 30000
): Promise<T> {
  return request<T>(
    path,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
    timeoutMs
  )
}

export const api = {
  async createCase(
    input: CreateCaseInput
  ): Promise<CreateCaseResponse> {
    const description = input.description.trim()

    if (!description || description.length > 10000) {
      throw new ApiError(
        'Enter a valid description of your issue.',
        400
      )
    }

    const files = input.files || []

    if (files.length > 10) {
      throw new ApiError(
        'You can upload a maximum of 10 files.',
        413
      )
    }

    const maxFileSize = 10 * 1024 * 1024
    const maxTotalSize = 25 * 1024 * 1024

    let totalSize = 0

    const form = new FormData()

    form.append('user_description', description)

    form.append(
      'allow_ai_vision',
      String(input.allowAiVision === true)
    )

    if (input.language) {
      form.append(
        'preferred_response_language',
        input.language
      )
    }

    if (input.countryCode) {
      form.append(
        'consumer_country_code',
        input.countryCode.toUpperCase()
      )
    }

    if (input.locale) {
      form.append('locale', input.locale)
    }

    if (input.timezone) {
      form.append('user_timezone', input.timezone)
    }

    for (const file of files) {
      if (file.size === 0) {
        throw new ApiError(
          'Empty files cannot be uploaded.',
          400
        )
      }

      if (file.size > maxFileSize) {
        throw new ApiError(
          'Each file must be smaller than or equal to 10 MB.',
          413
        )
      }

      totalSize += file.size

      if (totalSize > maxTotalSize) {
        throw new ApiError(
          'Total upload size cannot exceed 25 MB.',
          413
        )
      }

      form.append('files', file)
    }

    return request<CreateCaseResponse>(
      '/cases',
      {
        method: 'POST',
        body: form,
      },
      300000
    )
  },

  listCases(
    limit = 20,
    offset = 0
  ): Promise<CaseSummary[]> {
    const params = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    })

    return request<CaseSummary[]>(
      `/cases?${params.toString()}`
    )
  },

  getCase(caseId: string): Promise<RecoveryCase> {
    return request<RecoveryCase>(
      casePath(caseId)
    )
  },

  processCase(
    caseId: string,
    version: number,
    allowAiProcessing: boolean
  ): Promise<RecoveryCase> {
    if (allowAiProcessing !== true) {
      throw new ApiError(
        'AI processing requires your explicit consent.',
        400
      )
    }

    return post<RecoveryCase>(
      `${casePath(caseId)}/process`,
      {
        expected_version: version,
        allow_ai_processing: true,
      },
      300000
    )
  },

  retryCase(
    caseId: string,
    version: number,
    allowAiProcessing: boolean,
    additionalInformation?: string
  ): Promise<RecoveryCase> {
    if (allowAiProcessing !== true) {
      throw new ApiError(
        'Retrying AI analysis requires your explicit consent.',
        400
      )
    }

    if (!caseId.trim()) {
      throw new ApiError(
        'A valid case ID is required.',
        400
      )
    }

    if (
      !Number.isSafeInteger(version) ||
      version < 1
    ) {
      throw new ApiError(
        'Refresh your case before retrying.',
        400
      )
    }

    const information =
      additionalInformation?.trim() || ''

    if (Array.from(information).length > 10000) {
      throw new ApiError(
        'Additional information cannot exceed 10,000 characters.',
        400
      )
    }

    return post<RecoveryCase>(
      `${casePath(caseId)}/retry`,
      {
        expected_version: version,
        allow_ai_processing: true,
        additional_information: information || null,
      },
      300000
    )
  },

  requestApproval(
    caseId: string,
    version: number,
    actionId: string
  ): Promise<RecoveryCase> {
    return post<RecoveryCase>(
      `${casePath(caseId)}/approval/request`,
      {
        expected_version: version,
        action_id: actionId,
      }
    )
  },

  editDraft(
    caseId: string,
    version: number,
    actionId: string,
    subject: string,
    body: string,
    draftId: string,
    draftVersion: number
  ): Promise<RecoveryCase> {
    return request<RecoveryCase>(
      `${casePath(caseId)}/draft`,
      {
        method: 'PATCH',
        body: JSON.stringify({
          expected_version: version,
          action_id: actionId,
          subject,
          body,
          expected_draft_id: draftId,
          expected_draft_version: draftVersion,
        }),
      }
    )
  },

  decideApproval(
    caseId: string,
    version: number,
    approvalId: string,
    approved: boolean,
    feedback?: string
  ): Promise<RecoveryCase> {
    return post<RecoveryCase>(
      `${casePath(caseId)}/approval/decide`,
      {
        expected_version: version,
        approval_id: approvalId,
        approved,
        feedback: feedback || null,
      }
    )
  },

  completeAction(
    caseId: string,
    version: number,
    actionId: string,
    confirmed: boolean,
    resultSummary: string,
    externalReference?: string
  ): Promise<RecoveryCase> {
    return post<RecoveryCase>(
      `${casePath(caseId)}/actions/complete`,
      {
        expected_version: version,
        action_id: actionId,
        confirmed,
        result_summary: resultSummary,
        external_reference:
          externalReference || null,
      }
    )
  },

  scheduleFollowup(
    caseId: string,
    version: number,
    reason: string,
    scheduledAt: string,
    actionId?: string
  ): Promise<RecoveryCase> {
    return post<RecoveryCase>(
      `${casePath(caseId)}/followups`,
      {
        expected_version: version,
        reason,
        scheduled_at: scheduledAt,
        action_id: actionId || null,
      }
    )
  },

  getDueFollowups(
    caseId: string
  ): Promise<Record<string, unknown>[]> {
    return request<Record<string, unknown>[]>(
      `${casePath(caseId)}/followups/due`
    )
  },

  completeFollowup(
    caseId: string,
    version: number,
    followupId: string,
    responseSummary: string
  ): Promise<RecoveryCase> {
    return post<RecoveryCase>(
      `${casePath(caseId)}/followups/complete`,
      {
        expected_version: version,
        followup_id: followupId,
        response_summary: responseSummary,
      }
    )
  },

  resolveCase(
    caseId: string,
    version: number,
    confirmed: boolean,
    resolutionSummary: string
  ): Promise<RecoveryCase> {
    return post<RecoveryCase>(
      `${casePath(caseId)}/resolve`,
      {
        expected_version: version,
        confirmed,
        resolution_summary: resolutionSummary,
      }
    )
  },

  deleteCase(
    caseId: string,
    version: number,
    confirmed: boolean
  ): Promise<{
    case_id: string
    deleted: boolean
  }> {
    if (confirmed !== true) {
      throw new ApiError(
        'Deletion requires your confirmation.',
        400
      )
    }

    return request(
      casePath(caseId),
      {
        method: 'DELETE',
        body: JSON.stringify({
          expected_version: version,
          confirmed: true,
        }),
      }
    )
  },
}
