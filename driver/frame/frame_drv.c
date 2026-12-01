#include <linux/module.h>
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/mutex.h>
#include <linux/vmalloc.h>

#define FRAME_SIZE (3 * 320 * 320)   /* 307200 bytes (HWC uint8) */

static unsigned char *frame_buf;
static DEFINE_MUTEX(frame_lock);

static ssize_t frame_read(struct file *f, char __user *ubuf,
                         size_t len, loff_t *off)
{
    ssize_t ret;

    mutex_lock(&frame_lock);
    ret = simple_read_from_buffer(ubuf, len, off, frame_buf, FRAME_SIZE);
    mutex_unlock(&frame_lock);
    return ret;
}

static ssize_t frame_write(struct file *f, const char __user *ubuf,
                          size_t len, loff_t *off)
{
    ssize_t ret;

    mutex_lock(&frame_lock);
    ret = simple_write_to_buffer(frame_buf, FRAME_SIZE, off, ubuf, len);
    mutex_unlock(&frame_lock);

    if (ret > 0 && *off == FRAME_SIZE)
        pr_info("frame: new frame loaded\n");
    return ret;
}

static const struct file_operations frame_fops = {
    .owner  = THIS_MODULE,
    .read   = frame_read,
    .write  = frame_write,
    .llseek = default_llseek,
};

static struct miscdevice frame_dev = {
    .minor = MISC_DYNAMIC_MINOR,
    .name  = "frame",
    .fops  = &frame_fops,
    .mode  = 0666,
};

static int __init frame_init(void)
{
    int ret;

    frame_buf = vzalloc(FRAME_SIZE);
    if (!frame_buf)
        return -ENOMEM;

    ret = misc_register(&frame_dev);
    if (ret) {
        vfree(frame_buf);
        pr_err("frame: register failed (%d)\n", ret);
        return ret;
    }

    pr_info("frame: /dev/frame ready (%d bytes)\n", FRAME_SIZE);
    return 0;
}

static void __exit frame_exit(void)
{
    misc_deregister(&frame_dev);
    vfree(frame_buf);
    pr_info("frame: removed\n");
}

module_init(frame_init);
module_exit(frame_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Virtual VisDrone camera frame device");
