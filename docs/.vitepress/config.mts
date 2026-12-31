import { defineConfig } from 'vitepress'

const REPO_URL = 'https://github.com/AI45Lab/SAfactory'

export default defineConfig({
  base: '/SAfactory/',
  cleanUrls: true,
  lastUpdated: true,
  srcExclude: ['AGENTS.md'],

  markdown: {
    config(md) {
      md.core.ruler.after('inline', 'rewrite-repo-relative-links', (state) => {
        for (const token of state.tokens) {
          if (token.type !== 'inline' || !token.children) {
            continue
          }
          for (const child of token.children) {
            if (child.type !== 'link_open') {
              continue
            }
            const href = child.attrGet('href')
            if (!href || !href.startsWith('../../')) {
              continue
            }
            const targetPath = href.slice('../../'.length)
            const [pathWithoutHash, hash] = targetPath.split('#')
            const kind = pathWithoutHash.endsWith('/') ? 'tree' : 'blob'
            const suffix = hash ? `#${hash}` : ''
            child.attrSet(
              'href',
              `${REPO_URL}/${kind}/v2/${pathWithoutHash}${suffix}`,
            )
          }
        }
      })
    },
  },

  rewrites(id) {
    if (id === 'archive/README.md') {
      return 'archive/index.md'
    }
    if (/^(guides|internal|reference)\/.+_CN\.md$/.test(id)) {
      return id.replace(/_CN\.md$/, '.md')
    }
    if (/^(guides|internal|reference)\/.+\.md$/.test(id)) {
      return `en/${id}`
    }
    return id
  },

  themeConfig: {
    search: {
      provider: 'local',
    },
    socialLinks: [{ icon: 'github', link: REPO_URL }],
  },

  locales: {
    root: {
      label: '简体中文',
      lang: 'zh-CN',
      title: 'SAfactory',
      description: '面向智能体评测、轨迹采集和强化学习训练的可扩展基础设施',
      themeConfig: {
        nav: [
          { text: '指南', link: '/guides/custom-environment' },
          { text: '运行时', link: '/internal/rjob-mode' },
          { text: '参考', link: '/reference/configuration' },
          { text: '归档', link: '/archive/' },
        ],
        sidebar: [
          {
            text: '快速开始',
            items: [{ text: '概览', link: '/' }],
          },
          {
            text: '使用指南',
            items: [
              { text: '自定义环境接入', link: '/guides/custom-environment' },
              { text: 'Rule Evaluator 评测', link: '/guides/evaluation' },
              { text: '强化学习训练', link: '/guides/rl-training' },
              { text: '数据管理器', link: '/guides/data-manager' },
              { text: 'S3 + LanceDB 存储', link: '/guides/S3+LanceDB-storage' },
            ],
          },
          {
            text: '运行时',
            items: [
              { text: 'RJob 模式', link: '/internal/rjob-mode' },
              { text: 'Sandbox 模式', link: '/internal/sandbox-mode' },
            ],
          },
          {
            text: '参考文档',
            items: [
              { text: 'CLI 与配置参数', link: '/reference/configuration' },
              { text: '支持的环境', link: '/reference/environments' },
              { text: 'Gateway 参考', link: '/reference/gateway' },
            ],
          },
          {
            text: '归档（Archive）',
            collapsed: true,
            items: [{ text: '归档规范与索引', link: '/archive/' }],
          },
        ],
        outline: {
          label: '本页目录',
        },
        docFooter: {
          prev: '上一页',
          next: '下一页',
        },
        lastUpdated: {
          text: '最后更新于',
        },
        returnToTopLabel: '回到顶部',
        sidebarMenuLabel: '菜单',
        darkModeSwitchLabel: '主题',
      },
    },
    en: {
      label: 'English',
      lang: 'en-US',
      link: '/en/',
      title: 'SAfactory',
      description: 'Scalable agentic infrastructure for evaluation, trajectory collection, and RL training',
      themeConfig: {
        nav: [
          { text: 'Guides', link: '/en/guides/custom-environment' },
          { text: 'Runtime', link: '/en/internal/rjob-mode' },
          { text: 'Reference', link: '/en/reference/configuration' },
          { text: 'Archive', link: '/archive/' },
        ],
        sidebar: [
          {
            text: 'Quickstart',
            items: [{ text: 'Overview', link: '/en/' }],
          },
          {
            text: 'Guides',
            items: [
              { text: 'Custom Environments', link: '/en/guides/custom-environment' },
              { text: 'Rule Evaluator', link: '/en/guides/evaluation' },
              { text: 'RL Training', link: '/en/guides/rl-training' },
              { text: 'Data Manager', link: '/en/guides/data-manager' },
              { text: 'S3 + LanceDB Storage', link: '/en/guides/S3+LanceDB-storage' },
            ],
          },
          {
            text: 'Runtime',
            items: [
              { text: 'RJob Mode', link: '/en/internal/rjob-mode' },
              { text: 'Sandbox Mode', link: '/en/internal/sandbox-mode' },
            ],
          },
          {
            text: 'Reference',
            items: [
              { text: 'CLI & Configuration', link: '/en/reference/configuration' },
              { text: 'Supported Environments', link: '/en/reference/environments' },
              { text: 'Gateway Reference', link: '/en/reference/gateway' },
            ],
          },
          {
            text: 'Archive',
            collapsed: true,
            items: [{ text: 'Archive Policy & Index', link: '/archive/' }],
          },
        ],
      },
    },
  },
})
