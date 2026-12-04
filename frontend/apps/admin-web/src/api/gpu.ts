import type { HttpRequestMeta } from '@repo/http-client'
import { request } from './request'

/** GPU 状态：online=在线 | stale=心跳过期 | offline=离线 */
export type GpuStatus = 'online' | 'stale' | 'offline'

/** GPU 架构展示文案;未收录架构保留原值,避免影响现有 nvidia/rocm/cann/cpu。 */
export const GPU_ARCH_LABELS: Record<string, string> = {
  level_zero: 'Level Zero / Intel Arc',
  vulkan: 'Vulkan / Intel Arc',
  npu: 'Intel NPU（AI Boost）',
}

/** 无独立显存、共用系统内存的设备（核显 / NPU）：显示口径与独显不同。 */
export function isSharedMemoryGpu(arch: string | null | undefined): boolean {
  const a = (arch ?? '').trim().toLowerCase()
  return a === 'npu' || a === 'level_zero' || a === 'vulkan'
}

/** 采集器没有利用率/温度数据源的架构：显示 — 而不是 0% 假值。 */
export function lacksLiveGpuMetrics(arch: string | null | undefined): boolean {
  const a = (arch ?? '').trim().toLowerCase()
  return a === 'npu' || a === 'level_zero'
}

/** 将后端 arch 原值转换为面向用户的展示文案。 */
export function gpuArchLabel(arch: string | null | undefined): string {
  if (!arch) return ''
  const normalized = arch.trim().toLowerCase()
  return GPU_ARCH_LABELS[normalized] ?? arch
}

/** GPU 实时指标摘要（来自节点心跳镜像；节点离线/未上报时为 null） */
export interface GpuRuntime {
  /** 已用显存（GB） */
  used_vram_gb: number
  /** 显存利用率 0-100 */
  memory_utilization: number
  /** GPU 核心利用率 0-100 */
  utilization: number
  /** 温度（℃） */
  temperature: number
  /** 风扇转速百分比 0-100 */
  fan_speed: number
  /** 当前功耗（W） */
  power_draw_w: number
  /** 功耗上限（W） */
  power_limit_w: number
  /** SM 时钟频率（MHz） */
  sm_clock_mhz: number
  /** 显存时钟频率（MHz） */
  mem_clock_mhz: number
  /** GPU 上下文进程数 */
  process_count: number
}

/** GPU 信息（对应后端 GpuSchema） */
export interface GpuData {
  /** 主键ID（自增） */
  id: number
  /** GPU 硬件 UUID（全局唯一） */
  uuid: string
  /** 所属节点ID */
  node_id: string
  /** GPU 在节点内的序号（从 0 开始） */
  index: number
  /** GPU 型号名称 */
  name: string
  /** 软件栈名，如 nvidia / cann / rocm / level_zero / cpu */
  arch: string
  /** 显存总量（GB） */
  total_vram_gb: number
  /** 驱动版本（可空） */
  driver_version: string | null
  /** 架构专属扩展槽；Intel 卡含 soc_model（核显 igpu=1）与 render_node（WSL2 为 /dev/dxg） */
  spec?: {
    soc_model?: string
    render_node?: string
    [key: string]: unknown
  }
  status: GpuStatus
  created_at: string
  updated_at: string
  /** 所属节点主机名（派生字段，无关联时为 null） */
  node_hostname: string | null
  /** 所属集群ID（派生字段，无关联时为 null） */
  cluster_id: number | null
  /** 所属集群名（派生字段，无关联时为 null） */
  cluster_name: string | null
  /** 实时指标摘要（节点离线/心跳未上报时为 null） */
  runtime: GpuRuntime | null
}

/** GPU 分页数据（GET /api/v1/admin/gpus） */
export interface GpuPageData {
  items: GpuData[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

/** 列出GPU查询参数 */
export interface ListGpusParams {
  /** 节点ID */
  node_id?: string
  /** GPU状态，不传则列出全部 */
  status?: GpuStatus
  /** 页码，从1开始 */
  page?: number
  /** 每页条数，最大100 */
  page_size?: number
}

/** 列出GPU（GET /api/v1/admin/gpus）；meta 可选，静默轮询传 { silentError: true } 抑制统一错误提示 */
export function listGpus(
  params: ListGpusParams,
  signal?: AbortSignal,
  meta?: HttpRequestMeta,
): Promise<GpuPageData> {
  return request({ url: '/admin/gpus', method: 'GET', params, signal, meta })
}

/** 获取GPU详情（GET /api/v1/admin/gpus/{gpu_id}） */
export function getGpu(gpuId: number): Promise<GpuData> {
  return request({ url: `/admin/gpus/${gpuId}`, method: 'GET' })
}
