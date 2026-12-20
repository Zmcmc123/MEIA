export function createSerialQueue() {
  let tail = Promise.resolve()

  return {
    // 任务按提交顺序逐个执行；返回的 promise 交给调用方处理失败。
    run(task) {
      const result = tail.then(task, task)
      tail = result.catch(() => {})
      return result
    },
    // 等待已提交的全部任务结束，本身不会拒绝。
    settled() {
      return tail
    },
  }
}
